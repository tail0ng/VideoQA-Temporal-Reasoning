import csv
import json

import pytest

from src.evaluation.evaluate import evaluate_prediction, evaluate_predictions, read_predictions
from src.evaluation.paired import export_paired


CHOICES = [{"label": "A", "text": "opening"}, {"label": "B", "text": "closing"},
           {"label": "C", "text": "remaining unchanged"}]


@pytest.mark.parametrize("prediction", [
    "B", " b ", "B.", "B)", "(b)", "[B]", "Answer: B", "answer:B",
    "B. closing", "B) closing", "Answer: b. CLOSING", " CLOSING ",
])
def test_correct_supported_answers(prediction):
    result = evaluate_prediction(prediction, "B. closing", CHOICES)
    assert result["prediction"] == prediction
    assert result["prediction_label"] == result["ground_truth_label"] == "B"
    assert result["is_valid"] and result["is_correct"]
    assert result["error"] is None


def test_valid_wrong_answer_is_not_invalid():
    result = evaluate_prediction("A", "B. closing", CHOICES)
    assert result["prediction_label"] == "A"
    assert result["is_valid"] and not result["is_correct"]
    assert result["error"] is None


@pytest.mark.parametrize("prediction,error", [
    (None, "missing_prediction"), ("", "empty_prediction"), (" \n ", "empty_prediction"),
    (0, "invalid_type"), (True, "invalid_type"), (["B"], "invalid_type"),
    ("D", "option_not_available"), ("E. closing", "option_not_available"),
    ("A. closing", "label_text_mismatch"), ("B. opening", "label_text_mismatch"),
    ("A or B", "invalid_format"), ("B\nA", "invalid_format"),
    ("The video shows a door closing", "invalid_format"), ("1", "invalid_format"),
    ("B because the door moves", "invalid_format"),
])
def test_invalid_predictions_are_wrong_with_reason(prediction, error):
    result = evaluate_prediction(prediction, "B. closing", CHOICES)
    assert not result["is_valid"] and not result["is_correct"]
    assert result["prediction_label"] is None
    assert result["error"] == error


def test_text_matching_does_not_guess_between_duplicate_options():
    choices = [{"label": "A", "text": "same"}, {"label": "B", "text": "SAME"}]
    assert evaluate_prediction("same", "A. same", choices)["error"] == "ambiguous_prediction"
    assert evaluate_prediction("A", "A. same", choices)["is_correct"]


@pytest.mark.parametrize("ground_truth", ["D", "B. opening", "", None])
def test_invalid_reference_answer_raises(ground_truth):
    with pytest.raises(ValueError, match="Invalid ground truth"):
        evaluate_prediction("B", ground_truth, CHOICES)


def test_invalid_reference_choices_raise():
    with pytest.raises(ValueError, match="Reference choices"):
        evaluate_prediction("A", "A", [{"label": "A", "text": "one"},
                                       {"label": "A", "text": "two"}])


@pytest.fixture
def questions(tmp_path):
    rows = [{"question_id": f"q{i}", "video_id": f"video{i}",
             "dimension": "order", "choices": CHOICES, "answer": "B. closing"}
            for i in range(1, 5)]
    path = tmp_path / "questions.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return path


@pytest.mark.parametrize("suffix", [".csv", ".jsonl"])
def test_file_evaluation_joins_by_id_and_counts_missing_in_denominator(tmp_path, questions, suffix):
    path = tmp_path / f"predictions{suffix}"
    rows = [{"question_id": "q3", "prediction": "D"},
            {"question_id": "q1", "prediction": "B"},
            {"question_id": "q2", "prediction": "A"}]
    if suffix == ".csv":
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["question_id", "prediction"])
            writer.writeheader()
            writer.writerows(rows)
    else:
        path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    result = evaluate_predictions(path, questions)
    assert result["summary"] == {"total": 4, "correct": 1, "incorrect": 3,
                                 "valid": 2, "invalid": 2, "missing": 1, "accuracy": 0.25}
    assert [row["question_id"] for row in result["results"]] == ["q1", "q2", "q3", "q4"]
    assert result["results"][2]["error"] == "option_not_available"
    assert result["results"][3]["error"] == "missing_prediction"


@pytest.mark.parametrize("content,error", [
    ('{"question_id":"q1","prediction":"A"}\n{"question_id":"q1","prediction":"B"}', "duplicate question_id"),
    ('{"question_id":"unknown","prediction":"B"}', "Unknown prediction"),
    ('{"question_id":"q1"}', "required fields"),
    ('{"question_id":1,"prediction":"B"}', "question_id must"),
    ('[]', "JSON object"), ('not json', "invalid JSON"),
])
def test_malformed_prediction_files_raise(tmp_path, questions, content, error):
    path = tmp_path / "predictions.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        evaluate_predictions(path, questions)


@pytest.mark.parametrize("content", [
    "question_id,answer\nq1,B\n", "question_id,prediction,prediction\nq1,A,B\n",
    "question_id,prediction\nq1,B,extra\n", "question_id,prediction\n,B\n",
])
def test_malformed_csv_is_rejected(tmp_path, content):
    path = tmp_path / "predictions.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        read_predictions(path)


def test_empty_prediction_file_scores_all_questions_as_missing(tmp_path, questions):
    path = tmp_path / "predictions.jsonl"
    path.touch()
    summary = evaluate_predictions(path, questions)["summary"]
    assert summary["total"] == summary["invalid"] == summary["missing"] == 4
    assert summary["correct"] == summary["accuracy"] == 0


def test_duplicate_reference_ids_are_rejected(tmp_path, questions):
    rows = questions.read_text().splitlines()
    questions.write_text(rows[0] + "\n" + rows[0], encoding="utf-8")
    path = tmp_path / "predictions.jsonl"
    path.touch()
    with pytest.raises(ValueError, match="duplicate question_id"):
        evaluate_predictions(path, questions)


@pytest.fixture
def paired_sheets(tmp_path):
    samples = ["question_id,video_id,category,ground_truth"]
    keys = "run_id,configuration,question_id,video_id,category,status"
    predictions = [keys + ",prediction,is_valid,is_correct"]
    resources = [keys + ",visual_tokens,inference_time_s,peak_vram_mib"]
    for i in range(1, 6):
        category = "Attribute Change" if i < 3 else "Event Order"
        sample = f"q{i},v{i},{category}"
        samples.append(f"{sample},A. opening")
        for config in ("A", "B", "C_prime"):
            key = f"run,{config},{sample}"
            score = {"A": "?,false,false", "B": "A,true,true", "C_prime": "B,true,false"}[config]
            if (i, config) != (3, "A"):
                status = "failed" if (i, config) == (4, "B") else "completed"
                predictions.append(f"{key},{status},{score}")
            tokens = {1: 105, 2: 106, 5: ""}.get(i, 100) if config == "C_prime" else 100
            resources.append(f"{key},completed,{tokens},0.8,500")
    resources[1:] = reversed(resources[1:])
    for name, rows in (("samples", samples), ("predictions", predictions), ("resource_usage", resources)):
        (tmp_path / f"pilot40_{name}.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return tmp_path


def test_common_denominator_and_token_threshold(paired_sheets):
    overall, change, order = export_paired(paired_sheets)
    assert overall["reference_samples"] == 5
    assert overall["valid_samples"] == change["valid_samples"] == 1
    assert [overall[f"accuracy_{k}"] for k in ("A", "B", "C_prime")] == [0, 1, 0]
    assert overall["delta_B_minus_A_pp"] == overall["delta_B_minus_C_prime_pp"] == 100
    assert overall["token_match_rate"] == 3 / 4
    assert change["token_match_rate"] == 1 / 2
    assert order["valid_samples"] == 0 and order["accuracy_B"] is None
    assert order["delta_B_minus_A_pp"] is None
    with (paired_sheets / "pilot40_results.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 15
    assert [r["question_id"] for r in rows if r["eligible"] == "true"] == ["q1"] * 3
    assert all(r["exclusion_reason"] for r in rows if r["eligible"] == "false")
    assert rows[2]["token_match_relative_error"] == "0.05"
    assert rows[2]["peak_vram_mib"] == "500" and rows[2]["inference_time_s"] == "0.8"


@pytest.mark.parametrize("duplicate", [True, False])
def test_reject_ambiguous_results(paired_sheets, duplicate):
    path = paired_sheets / "pilot40_predictions.csv"
    data = path.read_text(encoding="utf-8")
    data = data + data.splitlines()[1] if duplicate else data.replace("run,", "other,", 1)
    path.write_text(data, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate" if duplicate else "run_id"):
        export_paired(paired_sheets)
