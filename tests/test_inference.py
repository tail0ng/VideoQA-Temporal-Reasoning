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


def test_parse_question_accepts_pilot40_jsonl_schema():
    row = {
        "question_id": "1055981522:attribute_change:0",
        "video_id": "1055981522",
        "video_path": "videos/1055981522.mp4",
        "dimension": "attribute_change",
        "question": "What is happening to the 3d shapes?",
        "choices": [
            {"label": "A", "text": "disappearing"},
            {"label": "B", "text": "turning into spheres"},
        ],
        "answer": "B. turning into spheres",
        "selection_pair_id": "tempcompass-pilot40-v1:attribute_change:1055981522",
    }
    parsed = parse_question(row)
    assert parsed.category == "attribute_change"
    assert parsed.options == {"A": "disappearing", "B": "turning into spheres"}
    assert parsed.pair_id == "tempcompass-pilot40-v1:attribute_change:1055981522"
    assert not hasattr(parsed, "answer")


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

    def __call__(self, images=None, **kwargs):
        if images is None:
            return {"input_ids": torch.tensor([[1, 2, 3, 4, 5]])}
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


def test_text_only_and_single_frame_diagnostics(tmp_path, monkeypatch):
    question = parse_question(
        dict(
            question_id="q-diag",
            video_id="v",
            category="attribute_change",
            question="Brighter?\nA. Yes\nB. No",
        )
    )
    image = Image.new("RGB", (596, 336))
    monkeypatch.setattr(run, "get_frames", lambda *args: {"A": [image] * 12, "B": [image] * 60})
    monkeypatch.setattr("src.inference.engine._generate", lambda *args: "Answer: A")
    model = SimpleNamespace(
        config=SimpleNamespace(_attn_implementation="sdpa"),
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    rows = run.run_experiment(
        model=model,
        processor=TestProcessor(),
        questions=[question],
        phase="pilot",
        video_dir=tmp_path,
        manifest_dir=tmp_path,
        output_dir=tmp_path / "diag",
        configs=("T", "S"),
    )
    by_cfg = {row["config"]: row for row in rows}
    assert by_cfg["T"]["image_count"] == 0 and by_cfg["T"]["visual_tokens"] == 0
    assert by_cfg["T"]["prediction"] == "A" and by_cfg["T"]["status"] == "ok"
    assert by_cfg["S"]["image_count"] == 1 and by_cfg["S"]["visual_tokens"] == 112
    assert by_cfg["S"]["prediction"] == "A" and by_cfg["S"]["status"] == "ok"


def test_drive_backup_restore_and_driver_change_resume(tmp_path, monkeypatch):
    questions = [
        parse_question(
            dict(
                question_id=f"q{i}",
                video_id="v",
                category="order",
                question="First?\nA. Orange\nB. Green",
            )
        )
        for i in range(2)
    ]
    image = Image.new("RGB", (596, 336))
    monkeypatch.setattr(run, "get_frames", lambda *args: {"A": [image] * 12, "B": [image] * 60})
    calls = []

    def generate(model, processor, inputs, stats):
        calls.append(stats["image_count"])
        if len(calls) == 4:
            raise KeyboardInterrupt("simulated Colab disconnect")
        return "B"

    monkeypatch.setattr("src.inference.engine._generate", generate)
    model = SimpleNamespace(
        config=SimpleNamespace(_attn_implementation="sdpa"),
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    local_dir = tmp_path / "local_run"
    drive_dir = tmp_path / "drive_backup"
    with pytest.raises(KeyboardInterrupt):
        run.run_experiment(
            model=model,
            processor=TestProcessor(),
            questions=questions,
            phase="pilot",
            video_dir=tmp_path,
            manifest_dir=tmp_path,
            output_dir=local_dir,
            backup_dir=drive_dir,
            checkpoint_every=2,
            sync_every=2,
        )
    # Final sync in `finally` saved all 3 completed rows of q0 before disconnect.
    assert (drive_dir / "predictions.jsonl").is_file()
    assert len((drive_dir / "predictions.jsonl").read_text().splitlines()) == 3

    # Wipe local SSD (simulating a brand-new Colab VM) and simulate driver version change.
    for p in local_dir.iterdir():
        p.unlink()
    local_dir.rmdir()
    saved_cfg = json.loads((drive_dir / "run_config.json").read_text())
    saved_cfg["driver"] = "550.00.00"
    (drive_dir / "run_config.json").write_text(json.dumps(saved_cfg, indent=2))

    # Resume seamlessly from Drive backup for remaining q1 (3 rows only).
    rows = run.run_experiment(
        model=model,
        processor=TestProcessor(),
        questions=questions,
        phase="pilot",
        video_dir=tmp_path,
        manifest_dir=tmp_path,
        output_dir=local_dir,
        backup_dir=drive_dir,
        checkpoint_every=2,
        sync_every=2,
    )
    assert len(rows) == 6
    assert all(row["status"] == "ok" for row in rows)
    # 3 succeeded + 1 interrupted in session 1, then 3 remaining in session 2 = 7 calls total.
    assert len(calls) == 7
    status = json.loads((drive_dir / "checkpoint_status.json").read_text())
    assert status["complete"] is True and status["finished_rows"] == 6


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
