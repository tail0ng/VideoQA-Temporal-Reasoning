"""One-question Qwen inference for both notebooks and batch experiments."""

from __future__ import annotations

import gc
import re
from time import perf_counter
from typing import Sequence

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from .inputs import Frame
from .runtime import resolve_precision
from .token_budget import (
    FACTOR,
    MATCH_TOLERANCE,
    Budget,
    capped_size,
    count_visual_tokens,
    match_size,
)

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
GENERATION = {"do_sample": False, "max_new_tokens": 8, "num_beams": 1}
MIB = 1024**2


def load_processor():
    return AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION, use_fast=False)


def load_model(precision: str = "auto", *, mode: str = "pilot"):
    """Load model weights on a single CUDA device using the selected experiment precision."""
    precision = resolve_precision(mode, precision)
    if precision is None:
        raise ValueError("Use load_processor() for tokens mode")
    dtype = torch.bfloat16
    kwargs = {}
    if precision == "nf4":
        from transformers import BitsAndBytesConfig

        dtype = torch.float16
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            llm_int8_skip_modules=["visual", "lm_head"],
        )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        device_map={"": torch.cuda.current_device()},
        **kwargs,
    ).eval()
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        gen_cfg.do_sample = False
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(gen_cfg, attr):
                setattr(gen_cfg, attr, None)
    return model


def _read_image(item: Image.Image | Frame) -> Image.Image:
    if isinstance(item, Frame):
        with Image.open(item.path) as image:
            return image.convert("RGB")
    return item.convert("RGB")


def parse_option_answer(raw: str, options: dict[str, str]) -> str | None:
    """Extract a single valid option letter without guessing from prose explanations."""
    cleaned = re.sub(r"^answer\s*:\s*", "", raw.strip(), count=1, flags=re.IGNORECASE).strip()
    match = re.fullmatch(r"([A-Z])[.)]?|\(([A-Z])\)|\[([A-Z])\]", cleaned.upper())
    if not match:
        return None
    letter = next(group for group in match.groups() if group)
    return letter if letter in options else None


def prepare(
    processor,
    images,
    question,
    options,
    budget,
    target_tokens,
    stats,
    *,
    allow_empty_images: bool = False,
):
    """Resize once, then let the processor normalize and tokenize without truncation."""
    if not images:
        if not allow_empty_images:
            raise ValueError("Images are required")
        text = f"Question: {question}"
        if options:
            text += "".join(f"\n{letter}. {value}" for letter, value in options.items())
            text += "\nReply with one option letter only."
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": text}]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = processor(
            text=[prompt],
            return_tensors="pt",
            add_special_tokens=False,
            truncation=False,
        )
        stats.update(
            visual_tokens=0,
            text_tokens=int(inputs["input_ids"].shape[1]),
            input_sizes=[],
        )
        return inputs

    vision = processor.image_processor
    if vision.patch_size * vision.merge_size != FACTOR:
        raise ValueError("Unexpected Qwen patch/merge size")
    resized = []
    content = []
    for item in images:
        image = _read_image(item)
        role = item.role if isinstance(item, Frame) else "full"
        size = capped_size(image.size, budget.full if role == "full" else budget.crop)
        if target_tokens is not None:
            size = match_size(image.size, size, target_tokens)
            if size is None:
                raise NoLargerGrid(f"No C′ resolution above A within source {image.size}")
        resized.append(image.resize(size, Image.Resampling.BICUBIC))
        if isinstance(item, Frame):
            label = role.replace("_", " ").title()
            prefix = f"\nt={item.timestamp:.3f}s | " if role == "full" else " | "
            content.append({"type": "text", "text": prefix + label + ": "})
        content.append({"type": "image"})
    text = f"\nQuestion: {question}"
    if options:
        text += "".join(f"\n{letter}. {value}" for letter, value in options.items())
        text += "\nReply with one option letter only."
    content.append({"type": "text", "text": text})
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[prompt],
        images=resized,
        return_tensors="pt",
        do_resize=False,
        add_special_tokens=False,
        truncation=False,
    )
    tokens = count_visual_tokens(inputs, processor, len(images))
    actual_sizes = [
        (w * vision.patch_size, h * vision.patch_size)
        for _, h, w in inputs["image_grid_thw"].tolist()
    ]
    if actual_sizes != [image.size for image in resized]:
        raise ValueError("Processor changed the selected image sizes")
    stats.update(
        visual_tokens=tokens,
        text_tokens=inputs["input_ids"].shape[1] - tokens,
        input_sizes=[f"{w}x{h}" for w, h in actual_sizes],
    )
    if target_tokens is not None:
        gap = abs(tokens - target_tokens) / target_tokens
        stats.update(token_gap_pct=100 * gap, token_match=gap <= MATCH_TOLERANCE)
    return inputs


class NoLargerGrid(ValueError):
    """C′ cannot fit within the original full frame."""


def _generate(model, processor, inputs, stats):
    device = model.device
    if (
        inputs["input_ids"].shape[1] + GENERATION["max_new_tokens"]
        > model.config.max_position_embeddings
    ):
        raise ValueError("Prompt exceeds model context")
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    device_inputs = None
    generated = None
    try:
        device_inputs = inputs.to(device)
        if cuda:
            torch.cuda.synchronize(device)
        start = perf_counter()
        generated = model.generate(**device_inputs, **GENERATION)
        if cuda:
            torch.cuda.synchronize(device)
        stats["inference_ms"] = (perf_counter() - start) * 1000
        new_ids = generated[0, device_inputs["input_ids"].shape[1] :]
        return processor.decode(new_ids, skip_special_tokens=True).strip()
    finally:
        if cuda:
            stats["peak_vram_mib"] = torch.cuda.max_memory_allocated(device) / MIB
        del generated, device_inputs


@torch.inference_mode()
def infer(
    model,
    processor,
    images: Sequence[Image.Image | Frame],
    question: str,
    options: dict[str, str] | None = None,
    *,
    budget: Budget = Budget(),
    target_tokens: int | None = None,
    allow_empty_images: bool = False,
) -> dict:
    """Pass model=None to measure processor tokens only. target_tokens selects C′."""
    start = perf_counter()
    stats = dict(
        status="error",
        error=None,
        prediction=None,
        raw_output=None,
        image_count=len(images),
        visual_tokens=None,
        text_tokens=None,
        input_sizes=None,
        target_tokens=target_tokens,
        token_gap_pct=None,
        token_match=None,
        preprocess_ms=None,
        inference_ms=None,
        total_ms=None,
        peak_vram_mib=None,
    )
    inputs = None
    try:
        if (not images and not allow_empty_images) or not question.strip():
            raise ValueError("Images and question are required")
        if target_tokens is not None and len(images) != 12:
            raise ValueError("C′ requires 12 full frames")
        inputs = prepare(
            processor,
            images,
            question,
            options,
            budget,
            target_tokens,
            stats,
            allow_empty_images=allow_empty_images,
        )
        stats["preprocess_ms"] = (perf_counter() - start) * 1000
        if model is None:
            stats["status"] = "processor_only"
        else:
            raw = _generate(model, processor, inputs, stats)
            stats["raw_output"] = raw
            if options:
                prediction = parse_option_answer(raw, options)
            else:
                prediction = raw or None
            stats.update(prediction=prediction, status="ok" if prediction else "invalid_answer")
    except NoLargerGrid as exc:
        stats.update(status="unmatched", token_match=False, error=str(exc))
    except torch.cuda.OutOfMemoryError as exc:
        stats.update(status="oom", error=str(exc))
    except Exception as exc:
        stats["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        del inputs
    stats["total_ms"] = (perf_counter() - start) * 1000
    if stats["status"] == "oom":
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return stats
