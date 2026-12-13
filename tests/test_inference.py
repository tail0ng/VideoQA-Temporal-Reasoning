import csv
import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from src.inference import run
from src.inference.engine import infer, load_model
from src.inference.inputs import parse_question, read_manifest, read_questions
from src.inference.runtime import resolve_precision
from src.inference.token_budget import Budget, capped_size, count_visual_tokens, match_size


def test_t4_pilot_selects_nf4_before_loading_and_preserves_main_protocol(monkeypatch):
    gpu = SimpleNamespace(name="Tesla T4", total_memory=14912 * 1024**2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: gpu)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation: False)
    assert resolve_precision("pilot", "auto") == "nf4"
    assert resolve_precision("main", "nf4") == "nf4"
    with pytest.raises(RuntimeError, match="main"):
        resolve_precision("main", "auto")
    with pytest.raises(RuntimeError, match="native BF16"):
        resolve_precision("pilot", "bf16")

    model = SimpleNamespace(eval=lambda: "loaded")
    kwargs = {}

    def load_checkpoint(name, **settings):
        kwargs.update(settings)
        return model

    monkeypatch.setattr("transformers.BitsAndBytesConfig", lambda **options: options)
    monkeypatch.setattr(
        "src.inference.engine.Qwen2_5_VLForConditionalGeneration.from_pretrained", load_checkpoint
    )
    assert load_model() == "loaded"
    assert kwargs["torch_dtype"] == torch.float16
    assert kwargs["quantization_config"]["bnb_4bit_quant_type"] == "nf4"
    assert kwargs["quantization_config"]["bnb_4bit_compute_dtype"] == torch.float16
    assert kwargs["device_map"] == {"": 0}

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation: True)
    assert resolve_precision("pilot", "auto") == "nf4"
    gpu.total_memory = 24 * 1024**3
    assert resolve_precision("pilot", "auto") == "bf16"
    assert resolve_precision("main", "auto") == "bf16"


def test_processor_only_can_skip_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_precision("tokens", "auto") is None
    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_precision("pilot", "auto")


def test_selected_grids_respect_the_source_and_actual_b_target():
    source = (596, 336)
    base = capped_size(source, 112)
    assert base == (392, 224)
    assert capped_size((298, 168), 28) == (196, 112)
    assert match_size(source, base, 2688) == (560, 308)
    assert match_size(source, (588, 336), 4000) is None
    assert match_size((336, 596), base[::-1], 2688) == (308, 560)


def test_counts_image_placeholders_and_rejects_missing_tokens():
    processor = SimpleNamespace(image_processor=SimpleNamespace(merge_size=2), image_token_id=7)
    inputs = {
        "image_grid_thw": torch.tensor([[1, 4, 4], [1, 2, 2]]),
        "input_ids": torch.tensor([[0, 7, 7, 7, 7, 1, 7]]),
    }
    assert count_visual_tokens(inputs, processor, 2) == 5
    with pytest.raises(ValueError, match="Missing images"):
        count_visual_tokens(inputs, processor, 3)
    inputs["input_ids"][0, -1] = 0
    with pytest.raises(ValueError, match="mismatch"):
        count_visual_tokens(inputs, processor, 2)


def test_samples_csv_and_main_split(tmp_path):
    path = tmp_path / "questions.csv"
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["Question ID", "Video ID", "Category", "Question", "Options", "Ground Truth"]
        )
        for i in range(40):
            category = "order" if i < 20 else "Attribute Change"
            writer.writerow([i, "0001", category, "First?", '["Orange", "Green"]', "B"])
    questions = read_questions(path, main=True)
    assert questions[0].video_id == "0001"
    assert questions[0].options == {"A": "Orange", "B": "Green"}
    assert not hasattr(questions[0], "ground_truth")
    path.write_text(path.read_text().replace("order", "action", 1))
    with pytest.raises(ValueError, match="20 Attribute"):
        read_questions(path, main=True)


def test_manifest_alignment_and_timestamp_fallback(tmp_path):
    path = tmp_path / "manifest.json"
    rows = [
        dict(
            sample_index=i,
            target_timestamp_s=i + 0.5,
            reported_timestamp_s=None,
            decoded_frame_index=i,
            image_path=f"{i}_{role}.png",
            role=role,
        )
        for i in range(12)
        for role in ("full", "top_left", "top_right", "bottom_left", "bottom_right")
    ]
    path.write_text(json.dumps({"A": rows[::5], "B": rows}))
    frames = read_manifest(path)
    assert frames["B"][5] == frames["A"][1]
    assert frames["B"][1].timestamp == 0.5
    rows[1]["decoded_frame_index"] = 1
    path.write_text(json.dumps({"A": rows[::5], "B": rows}))
    with pytest.raises(ValueError, match="Inconsistent"):
        read_manifest(path)


class TestProcessor:
    image_processor = SimpleNamespace(patch_size=14, merge_size=2)
    image_token_id = 7

    def apply_chat_template(self, messages, **kwargs):
        return "prompt"

    def __call__(self, images, **kwargs):
        grid = torch.tensor([[1, image.height // 14, image.width // 14] for image in images])
        count = int(grid.prod(dim=1).sum()) // 4
        return {"image_grid_thw": grid, "input_ids": torch.full((1, count), 7)}


def test_closest_mismatch_and_unavailable_grid():
    images = [Image.new("RGB", (596, 336))] * 12
    result = infer(None, TestProcessor(), images, "Test?", target_tokens=8000)
    assert result["token_match"] is False and result["token_gap_pct"] > 5
    result = infer(
        None, TestProcessor(), images, "Test?", budget=Budget(300, 28), target_tokens=8000
    )
    assert result["status"] == "unmatched" and result["visual_tokens"] is None


def test_generation_failure_does_not_lose_tokens_or_poison_resume(tmp_path, monkeypatch):
    question = parse_question(
        dict(
            question_id="q", video_id="v", category="order", question="First?\nA. Orange\nB. Green"
        )
    )
    image = Image.new("RGB", (596, 336))
    monkeypatch.setattr(run, "get_frames", lambda *args: {"A": [image] * 12, "B": [image] * 60})
    calls = []

    def generate(model, processor, inputs, stats):
        calls.append(stats["image_count"])
        if len(calls) == 2:
            raise torch.cuda.OutOfMemoryError("simulated OOM")
        return "A or B" if len(calls) == 1 else "B."

    monkeypatch.setattr("src.inference.engine._generate", generate)
    model = SimpleNamespace(
        config=SimpleNamespace(_attn_implementation="sdpa"),
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    kwargs = dict(
        model=model,
        processor=TestProcessor(),
        questions=[question],
        phase="pilot",
        video_dir=tmp_path,
        manifest_dir=tmp_path,
        output_dir=tmp_path,
    )
    rows = run.run_experiment(**kwargs)
    assert [row["status"] for row in rows] == ["invalid_answer", "oom", "ok"]
    assert rows[2]["target_tokens"] == rows[1]["visual_tokens"] > 0
    assert rows[0]["prediction"] is None
    assert rows[2]["prediction"] == "B"
    rows = run.run_experiment(**kwargs)
    assert calls == [12, 60, 12, 60]
    assert len((tmp_path / "predictions.jsonl").read_text().splitlines()) == 3
    with (tmp_path / "resource_usage.csv").open(encoding="utf-8-sig") as file:
        assert [row["config"] for row in csv.DictReader(file)] == ["A", "B", "C_prime"]
    with pytest.raises(ValueError, match="settings"):
        run.run_experiment(**kwargs, budget=Budget(72, 18))
