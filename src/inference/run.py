"""Run one model over a fixed list of questions with resumable JSONL, CSV, and Drive backup."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
from time import perf_counter, sleep
from typing import Sequence

import torch
import transformers

from src.preprocessing import process_video
from .engine import GENERATION, MIB, MODEL_ID, REVISION, infer, load_model, load_processor
from .inputs import (
    Question,
    check_full_split,
    check_main_split,
    read_manifest,
    read_questions,
)
from .token_budget import MATCH_TOLERANCE, Budget

VALID_PHASES = ("tokens", "pilot", "main", "full")
VALID_CONFIGS = ("A", "B", "C_prime", "T", "S")
FINISHED_STATUSES = frozenset({"ok", "invalid_answer", "processor_only", "unmatched"})
PROTOCOL_KEYS = (
    "model_id",
    "revision",
    "phase",
    "configs",
    "budget",
    "generation",
    "token_tolerance",
    "batch_size",
    "samples_sha256",
    "precision",
    "attention",
    "transformers",
)
SYNC_FILES = (
    "run_config.json",
    "smoke.json",
    "predictions.jsonl",
    "predictions.csv",
    "resource_usage.csv",
    "checkpoint_status.json",
)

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


def _atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding=encoding) as out:
        out.write(text)
        out.flush()
        try:
            os.fsync(out.fileno())
        except OSError:
            pass
    os.replace(temporary, path)


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    temporary = dst.with_name(f".{dst.name}.tmp")
    with src.open("rb") as inp, temporary.open("wb") as out:
        shutil.copyfileobj(inp, out, length=1024 * 1024)
        out.flush()
        try:
            os.fsync(out.fileno())
        except OSError:
            pass
    os.replace(temporary, dst)


def _load_rows(path: Path) -> dict[tuple[str, str], dict]:
    """Load JSONL checkpoint, keeping the latest record per (question_id, config).

    Tolerates a truncated trailing line caused by an abrupt VM/Colab disconnect.
    """
    rows: dict[tuple[str, str], dict] = {}
    if not path.is_file():
        return rows
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            if index == len(lines) - 1:
                print(
                    f"[WARN] Ignoring truncated trailing checkpoint line in {path}: {exc}",
                    flush=True,
                )
                break
            raise ValueError(f"Corrupt checkpoint line {index + 1} in {path}: {exc}") from exc
        rows[(row["question_id"], row["config"])] = row
    return rows


def _append_row(directory: Path, row: dict) -> None:
    """Crash-safe O(1) append of one inference record to predictions.jsonl."""
    path = directory / "predictions.jsonl"
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.flush()
        try:
            os.fsync(out.fileno())
        except OSError:
            pass


def _save(directory: Path, rows: list[dict]) -> None:
    """Write canonical deduplicated predictions.jsonl and rebuild both derived CSVs."""
    jsonl_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    _atomic_write_text(directory / "predictions.jsonl", jsonl_text)
    for name, columns in (("predictions", PREDICTIONS), ("resource_usage", RESOURCES)):
        path = directory / f"{name}.csv"
        temporary = path.with_name(f".{path.name}.tmp")
        with temporary.open("w", encoding="utf-8-sig", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                sizes = row.get("input_sizes") or []
                writer.writerow({**row, "input_sizes": " ".join(sizes)})
            out.flush()
            try:
                os.fsync(out.fileno())
            except OSError:
                pass
        os.replace(temporary, path)


def _write_checkpoint_status(
    directory: Path,
    *,
    run_id: str,
    phase: str,
    configs: list[str],
    rows: dict[tuple[str, str], dict],
    total_target: int,
) -> dict:
    finished_rows = sum(1 for row in rows.values() if row.get("status") in FINISHED_STATUSES)
    by_config: dict[str, dict[str, int]] = {}
    for cfg in configs:
        counts = Counter(row.get("status", "unknown") for (_, c), row in rows.items() if c == cfg)
        by_config[cfg] = dict(sorted(counts.items()))
    payload = {
        "run_id": run_id,
        "phase": phase,
        "configs": configs,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "recorded_rows": len(rows),
        "finished_rows": finished_rows,
        "total_target_rows": total_target,
        "percent_complete": round(100.0 * finished_rows / total_target, 2) if total_target else 0.0,
        "complete": finished_rows >= total_target and total_target > 0,
        "status_by_config": by_config,
    }
    _atomic_write_text(
        directory / "checkpoint_status.json",
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    )
    return payload


def sync_checkpoint(
    output_dir: Path, backup_dir: Path | None, *, strict: bool = False
) -> list[str]:
    """Atomically mirror lightweight checkpoint files from local SSD to backup_dir (e.g. Drive)."""
    if backup_dir is None:
        return []
    output_dir = Path(output_dir)
    backup_dir = Path(backup_dir)
    if output_dir.resolve() == backup_dir.resolve():
        return []
    synced: list[str] = []
    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
        for name in SYNC_FILES:
            src = output_dir / name
            if src.is_file():
                _atomic_copy(src, backup_dir / name)
                synced.append(name)
    except OSError as exc:
        if strict:
            raise
        print(f"[WARN] Checkpoint sync to {backup_dir} failed ({exc}); will retry.", flush=True)
    return synced


def restore_checkpoint(output_dir: Path, backup_dir: Path | None) -> int:
    """Restore newer checkpoint files from backup_dir (e.g. Google Drive) into output_dir."""
    if backup_dir is None:
        return 0
    output_dir = Path(output_dir)
    backup_dir = Path(backup_dir)
    if not backup_dir.is_dir() or output_dir.resolve() == backup_dir.resolve():
        return 0
    local_rows = _load_rows(output_dir / "predictions.jsonl")
    backup_rows = _load_rows(backup_dir / "predictions.jsonl")
    local_finished = sum(1 for r in local_rows.values() if r.get("status") in FINISHED_STATUSES)
    backup_finished = sum(1 for r in backup_rows.values() if r.get("status") in FINISHED_STATUSES)
    local_has_cfg = (output_dir / "run_config.json").is_file()
    backup_has_cfg = (backup_dir / "run_config.json").is_file()
    should_restore = (
        backup_finished > local_finished
        or (backup_finished == local_finished and len(backup_rows) > len(local_rows))
        or (not local_has_cfg and backup_has_cfg and len(local_rows) == 0)
    )
    if not should_restore:
        return 0
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in SYNC_FILES:
        src = backup_dir / name
        if src.is_file():
            _atomic_copy(src, output_dir / name)
    print(
        f"[RESTORE] Restored checkpoint from {backup_dir}: "
        f"{backup_finished} finished / {len(backup_rows)} total rows.",
        flush=True,
    )
    return len(backup_rows)


def _validate_configs(configs: Sequence[str]) -> list[str]:
    selected = list(configs)
    if not selected:
        raise ValueError("Select at least one configuration")
    if len(set(selected)) != len(selected):
        raise ValueError(f"Duplicate configuration in {selected}")
    unknown = [cfg for cfg in selected if cfg not in VALID_CONFIGS]
    if unknown:
        raise ValueError(f"Unknown configuration(s): {unknown}. Choose from {VALID_CONFIGS}")
    if "B" in selected and "C_prime" in selected and selected.index("B") > selected.index("C_prime"):
        raise ValueError("Configuration 'B' must precede 'C_prime'")
    return selected


def _protocol_signature(settings: dict) -> dict:
    sig = {key: settings.get(key) for key in PROTOCOL_KEYS}
    if sig["configs"] is None:
        sig["configs"] = ["A", "B", "C_prime"]
    return sig


def _format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    return f"{seconds / 3600:.2f}h"


def get_frames(q: Question, video_dir: Path, manifest_dir: Path):
    directory = manifest_dir / q.video_id
    manifest = directory / "manifest.json"
    if manifest.is_file():
        try:
            frames = read_manifest(manifest)
            if all(frame.path.is_file() for frame in frames["B"]):
                return frames
        except (OSError, ValueError):
            pass
    candidates = []
    if q.video_path:
        raw = Path(q.video_path)
        candidates.extend([raw, video_dir / raw, video_dir / raw.name])
    candidates.append(video_dir / f"{q.video_id}.mp4")
    video = next((path for path in candidates if path.is_file()), candidates[-1])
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
    configs: Sequence[str] = ("A", "B", "C_prime"),
    backup_dir: Path | None = None,
    checkpoint_every: int = 20,
    sync_every: int = 20,
) -> list[dict]:
    """One writer per run directory. Crash-safe O(1) checkpointing with optional Drive backup."""
    if phase not in VALID_PHASES or (model is None) != (phase == "tokens"):
        raise ValueError("Use model=None only for the tokens phase")
    selected_configs = _validate_configs(configs)
    if checkpoint_every < 1 or sync_every < 1:
        raise ValueError("checkpoint_every and sync_every must be positive integers")
    if not questions or len({q.question_id for q in questions}) != len(questions):
        raise ValueError("Each question needs a unique ID")
    if phase == "main":
        check_main_split(questions)
    elif phase == "full":
        check_full_split(questions)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    backup_path = Path(backup_dir) if backup_dir is not None else None
    restore_checkpoint(output_dir, backup_path)

    meta = environment(model)
    sample_json = json.dumps([asdict(q) for q in questions], ensure_ascii=False)
    session_info = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": meta["gpu"],
        "gpu_vram_mib": meta["gpu_vram_mib"],
        "driver": meta["driver"],
        "python": meta["python"],
        "torch": meta["torch"],
        "cuda": meta["cuda"],
    }
    settings = dict(
        **meta,
        phase=phase,
        configs=selected_configs,
        budget=asdict(budget),
        generation=GENERATION,
        token_tolerance=MATCH_TOLERANCE,
        batch_size=1,
        samples_sha256=hashlib.sha256(sample_json.encode()).hexdigest(),
    )
    config_path = output_dir / "run_config.json"
    if config_path.exists():
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        if _protocol_signature(saved) != _protocol_signature(settings):
            raise ValueError("Run settings or samples changed. Choose a new output directory.")
        sessions = list(saved.get("sessions", []))
        sessions.append(session_info)
        saved["sessions"] = sessions
        _atomic_write_text(config_path, json.dumps(saved, indent=2) + "\n")
    else:
        settings["sessions"] = [session_info]
        _atomic_write_text(config_path, json.dumps(settings, indent=2) + "\n")

    log = output_dir / "predictions.jsonl"
    rows = _load_rows(log)
    total_target = len(questions) * len(selected_configs)
    if rows:
        _save(output_dir, list(rows.values()))
    _write_checkpoint_status(
        output_dir,
        run_id=output_dir.name,
        phase=phase,
        configs=selected_configs,
        rows=rows,
        total_target=total_target,
    )
    sync_checkpoint(output_dir, backup_path)

    done_initial = sum(1 for row in rows.values() if row.get("status") in FINISHED_STATUSES)
    if done_initial:
        print(
            f"[RESUME] Skipping {done_initial}/{total_target} already finished rows "
            f"({100.0 * done_initial / total_target:.1f}%).",
            flush=True,
        )

    newly_done = 0
    loop_start = perf_counter()
    try:
        for q in questions:
            frames = None
            for config in selected_configs:
                key = (q.question_id, config)
                if rows.get(key, {}).get("status") in FINISHED_STATUSES:
                    continue
                try:
                    if config == "T":
                        images = []
                        target = None
                        allow_empty = True
                    else:
                        if frames is None:
                            frames = get_frames(q, Path(video_dir), Path(manifest_dir))
                        allow_empty = False
                        target = None
                        if config == "A":
                            images = frames["A"]
                        elif config == "B":
                            images = frames["B"]
                        elif config == "C_prime":
                            b_row = rows.get((q.question_id, "B"), {})
                            target = b_row.get("visual_tokens")
                            if not target:
                                raise ValueError("Missing B token measurement")
                            images = frames["A"]
                        elif config == "S":
                            mid = (len(frames["A"]) - 1) // 2
                            images = [frames["A"][mid]]
                        else:
                            raise ValueError(f"Unsupported config {config}")
                    result = infer(
                        model,
                        processor,
                        images,
                        q.question,
                        q.options,
                        budget=budget,
                        target_tokens=target,
                        allow_empty_images=allow_empty,
                    )
                except Exception as exc:
                    result = dict(status="error", error=f"{type(exc).__name__}: {exc}")
                row = dict(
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
                rows[key] = row
                _append_row(output_dir, row)
                newly_done += 1

                finished_now = sum(
                    1 for r in rows.values() if r.get("status") in FINISHED_STATUSES
                )
                elapsed = perf_counter() - loop_start
                remaining = max(0, total_target - finished_now)
                eta = (elapsed / newly_done) * remaining if newly_done else 0.0
                inf_ms = row.get("inference_ms")
                inf_txt = f"{inf_ms:.0f}ms" if isinstance(inf_ms, (int, float)) else "-"
                vis_txt = row.get("visual_tokens")
                print(
                    f"[{finished_now}/{total_target} | {100.0 * finished_now / total_target:5.1f}%] "
                    f"{q.question_id} {config} {row['status']} "
                    f"(vis={vis_txt}, inf={inf_txt}) "
                    f"| elapsed {_format_duration(elapsed)} | ETA {_format_duration(eta)}"
                    + (f" | {row['error']}" if row.get("error") else ""),
                    flush=True,
                )

                needs_compact = newly_done % checkpoint_every == 0
                needs_sync = backup_path is not None and newly_done % sync_every == 0
                if needs_compact or needs_sync:
                    _save(output_dir, list(rows.values()))
                    _write_checkpoint_status(
                        output_dir,
                        run_id=output_dir.name,
                        phase=phase,
                        configs=selected_configs,
                        rows=rows,
                        total_target=total_target,
                    )
                    if model is not None and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                if needs_sync:
                    synced = sync_checkpoint(output_dir, backup_path)
                    if synced:
                        print(
                            f"[CHECKPOINT] Synced {finished_now}/{total_target} rows to {backup_path}",
                            flush=True,
                        )
    finally:
        _save(output_dir, list(rows.values()))
        status = _write_checkpoint_status(
            output_dir,
            run_id=output_dir.name,
            phase=phase,
            configs=selected_configs,
            rows=rows,
            total_target=total_target,
        )
        if backup_path is not None and backup_path.resolve() != output_dir.resolve():
            synced = sync_checkpoint(output_dir, backup_path)
            if not synced:
                sleep(2)
                synced = sync_checkpoint(output_dir, backup_path)
            if synced:
                print(
                    f"[CHECKPOINT] Final sync complete ({status['finished_rows']}/{total_target} "
                    f"finished rows) -> {backup_path}",
                    flush=True,
                )
    return list(rows.values())


def load_run_config(path: Path) -> dict:
    """Load an experiment JSON configuration file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run Qwen2.5-VL-7B-Instruct A/B/C′/T/S token check or GPU inference."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/gpu_bf16_pilot40_v1.json"),
        help="Path to the experiment config JSON file.",
    )
    parser.add_argument("--mode", choices=VALID_PHASES, default=None)
    parser.add_argument("--precision", choices=("auto", "bf16", "nf4"), default=None)
    parser.add_argument(
        "--configs",
        nargs="+",
        choices=VALID_CONFIGS,
        default=None,
        help="Subset/order of configurations to run (default: A B C_prime).",
    )
    parser.add_argument("--questions", type=Path, default=None)
    parser.add_argument("--video-dir", type=Path, default=None)
    parser.add_argument("--manifest-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--backup-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--sync-every", type=int, default=20)
    parser.add_argument("--skip-smoke", action="store_true", help="Skip one-image warmup/smoke test.")
    args = parser.parse_args(argv)

    cfg = load_run_config(args.config) if args.config and args.config.is_file() else {}
    mode = args.mode or cfg.get("phase", "main")
    precision = args.precision or cfg.get("requested_precision", "bf16")
    selected_configs = args.configs or cfg.get("configs", list(("A", "B", "C_prime")))
    budget_cfg = cfg.get("budget", {})
    budget = Budget(full=int(budget_cfg.get("full", 112)), crop=int(budget_cfg.get("crop", 28)))
    paths = cfg.get("default_paths", {})
    questions_path = args.questions or Path(
        paths.get(
            "questions",
            "data/tempcompass/processed/multi-choice.jsonl"
            if mode == "full"
            else "data/tempcompass/subsets/pilot40_v1/questions.jsonl",
        )
    )
    video_dir = args.video_dir or Path(paths.get("video_dir", "data/tempcompass/videos"))
    manifest_dir = args.manifest_dir or Path(paths.get("manifest_dir", "outputs/tempcompass"))
    output_dir = args.out or Path(
        paths.get("output_dir", f"outputs/{mode}_{precision}_{'full' if mode == 'full' else 'pilot40_v1'}")
    )

    questions = read_questions(questions_path, main=(mode == "main"), full=(mode == "full"))
    processor = load_processor()
    model = None
    if mode != "tokens":
        started = perf_counter()
        model = load_model(precision, mode=mode)
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        if not args.skip_smoke:
            output_dir.mkdir(parents=True, exist_ok=True)
            restore_checkpoint(output_dir, args.backup_dir)
            smoke = environment(model)
            smoke["requested_precision"] = precision
            smoke["load_seconds"] = perf_counter() - started
            if model.device.type == "cuda":
                smoke["loaded_vram_mib"] = torch.cuda.memory_allocated(model.device) / MIB
            frame = get_frames(questions[0], video_dir, manifest_dir)["A"][5]
            prompt = "What is the main subject in this image? Answer briefly."
            warmup = infer(model, processor, [frame], prompt, budget=budget)
            result = (
                infer(model, processor, [frame], prompt, budget=budget)
                if warmup["status"] == "ok"
                else warmup
            )
            smoke.update(
                question=prompt,
                video_id=questions[0].video_id,
                warmup_status=warmup["status"],
                result=result,
            )
            _atomic_write_text(
                output_dir / "smoke.json",
                json.dumps(smoke, ensure_ascii=False, indent=2) + "\n",
            )
            sync_checkpoint(output_dir, args.backup_dir)
            if result["status"] != "ok":
                raise RuntimeError(f"Smoke test failed: {result.get('error')}")
    run_experiment(
        model,
        processor,
        questions,
        phase=mode,
        video_dir=video_dir,
        manifest_dir=manifest_dir,
        output_dir=output_dir,
        budget=budget,
        configs=selected_configs,
        backup_dir=args.backup_dir,
        checkpoint_every=args.checkpoint_every,
        sync_every=args.sync_every,
    )


if __name__ == "__main__":
    main()
