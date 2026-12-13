"""Run one model over a fixed list of questions with resumable JSONL and CSV output."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
from dataclasses import asdict
from pathlib import Path

import torch
import transformers

from src.preprocessing import process_video
from .engine import GENERATION, MIB, MODEL_ID, REVISION, infer
from .inputs import Question, check_main_split, read_manifest
from .token_budget import MATCH_TOLERANCE, Budget

IDENTITY = ["run_id", "phase", "question_id", "video_id", "pair_id", "category", "config"]
PREDICTIONS = IDENTITY + ["prediction", "raw_output", "status", "error"]
RESOURCES = IDENTITY + [
    "image_count",
    "input_sizes",
    "visual_tokens",
    "text_tokens",
    "target_tokens",
    "token_gap_pct",
    "token_match",
    "preprocess_ms",
    "inference_ms",
    "total_ms",
    "peak_vram_mib",
    "gpu",
    "gpu_vram_mib",
    "precision",
    "status",
    "error",
]


def environment(model) -> dict:
    info = dict(
        model_id=MODEL_ID,
        revision=REVISION,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        python=platform.python_version(),
        cuda=torch.version.cuda,
        gpu=None,
        gpu_vram_mib=None,
        driver=None,
        precision=None,
        attention=None,
    )
    if model is None:
        return info
    info["precision"] = "nf4" if getattr(model, "is_loaded_in_4bit", False) else str(model.dtype)
    info["attention"] = model.config._attn_implementation
    if model.device.type == "cuda":
        props = torch.cuda.get_device_properties(model.device)
        info.update(gpu=props.name, gpu_vram_mib=props.total_memory / MIB)
        try:
            info["driver"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
                timeout=5,
            ).splitlines()[0]
        except (OSError, subprocess.SubprocessError, IndexError):
            pass
    return info


def _save(directory: Path, rows: list[dict]):
    # JSONL is authoritative. A restart rebuilds both derived sheets from it.
    path = directory / "predictions.jsonl"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)
    for name, columns in (("predictions", PREDICTIONS), ("resource_usage", RESOURCES)):
        path = directory / f"{name}.csv"
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8-sig", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                sizes = row.get("input_sizes") or []
                writer.writerow({**row, "input_sizes": " ".join(sizes)})
        temporary.replace(path)


def get_frames(q: Question, video_dir: Path, manifest_dir: Path):
    directory = manifest_dir / q.video_id
    manifest = directory / "manifest.json"
    if not manifest.is_file():
        video = Path(q.video_path) if q.video_path else video_dir / f"{q.video_id}.mp4"
        if not video.is_file() and q.video_path:
            video = video_dir / video.name
        process_video(video, directory)
    return read_manifest(manifest)


def run_experiment(
    model,
    processor,
    questions: list[Question],
    *,
    phase: str,
    video_dir: Path,
    manifest_dir: Path,
    output_dir: Path,
    budget: Budget = Budget(),
) -> list[dict]:
    """One writer per run directory. Retry failed rows on resume, retaining valid results."""
    if phase not in {"pilot", "main", "tokens"} or (model is None) != (phase == "tokens"):
        raise ValueError("Use model=None only for the tokens phase")
    if not questions or len({q.question_id for q in questions}) != len(questions):
        raise ValueError("Each question needs a unique ID")
    if phase == "main":
        check_main_split(questions)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = environment(model)
    sample_json = json.dumps([asdict(q) for q in questions], ensure_ascii=False)
    settings = dict(
        **meta,
        phase=phase,
        budget=asdict(budget),
        generation=GENERATION,
        token_tolerance=MATCH_TOLERANCE,
        batch_size=1,
        samples_sha256=hashlib.sha256(sample_json.encode()).hexdigest(),
    )
    config_path = output_dir / "run_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != settings:
            raise ValueError("Run settings or samples changed. Choose a new output directory.")
    else:
        config_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    log = output_dir / "predictions.jsonl"
    rows = {}
    if log.is_file():
        for line in log.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            rows[row["question_id"], row["config"]] = row
        _save(output_dir, list(rows.values()))

    finished = {"ok", "invalid_answer", "processor_only", "unmatched"}
    for q in questions:
        frames = None
        for config in ("A", "B", "C_prime"):
            key = q.question_id, config
            if rows.get(key, {}).get("status") in finished:
                continue
            try:
                if frames is None:
                    frames = get_frames(q, Path(video_dir), Path(manifest_dir))
                target = None
                if config == "C_prime":
                    target = rows[q.question_id, "B"].get("visual_tokens")
                    if not target:
                        raise ValueError("Missing B token measurement")
                images = frames["B" if config == "B" else "A"]
                result = infer(
                    model,
                    processor,
                    images,
                    q.question,
                    q.options,
                    budget=budget,
                    target_tokens=target,
                )
            except Exception as exc:
                result = dict(status="error", error=f"{type(exc).__name__}: {exc}")
            rows[key] = dict(
                run_id=output_dir.name,
                phase=phase,
                question_id=q.question_id,
                video_id=q.video_id,
                category=q.category,
                pair_id=q.pair_id,
                config=config,
                gpu=meta["gpu"],
                gpu_vram_mib=meta["gpu_vram_mib"],
                precision=meta["precision"],
                **result,
            )
            _save(output_dir, list(rows.values()))
            print(q.question_id, config, result["status"], result.get("error") or "", flush=True)
    return list(rows.values())
