"""Evaluate CSV/JSONL predictions against a TempCompass question JSONL export.

Prediction files contain question_id and prediction (additional columns are
ignored). Join by ID, never row order. Missing/invalid answers count as wrong.
The default reference is the fixed 40-question subset, including its choices.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re

DEFAULT_QUESTIONS = Path("data/tempcompass/subsets/pilot40_v1/questions.jsonl")


def _normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def _options(choices: list[dict]) -> dict[str, str]:
    if not isinstance(choices, list) or not 2 <= len(choices) <= 4:
        raise ValueError("Reference choices must contain 2 to 4 labeled options")
    options = {}
    for index, choice in enumerate(choices):
        if (not isinstance(choice, dict) or choice.get("label") != "ABCD"[index]
                or not isinstance(choice.get("text"), str) or not choice["text"].strip()):
            raise ValueError("Reference choices require consecutive labels A-D and nonempty text")
        options[choice["label"]] = choice["text"]
    return options


def _parse_answer(answer: object, options: dict[str, str]) -> tuple[str | None, str | None]:
    if answer is None:
        return None, "missing_prediction"
    if not isinstance(answer, str):
        return None, "invalid_type"
    text = answer.strip()
    if not text:
        return None, "empty_prediction"
    # Only strip an explicit leading marker; never search prose for a letter.
    text = re.sub(r"^answer\s*:\s*", "", text, count=1, flags=re.IGNORECASE).strip()
    bare = re.fullmatch(r"([A-Za-z])[.)]?|\(([A-Za-z])\)|\[([A-Za-z])\]", text)
    if bare:
        label = next(value for value in bare.groups() if value).upper()
        return (label, None) if label in options else (None, "option_not_available")
    matches = [label for label, option in options.items() if _normalize(text) == _normalize(option)]
    if len(matches) == 1:
        return matches[0], None
    if len(matches) > 1:
        return None, "ambiguous_prediction"
    labeled = re.fullmatch(r"([A-Za-z])\s*[.):]\s*(.+)", text, flags=re.DOTALL)
    if labeled:
        label = labeled[1].upper()
        if label not in options:
            return None, "option_not_available"
        if _normalize(labeled[2]) == _normalize(options[label]):
            return label, None
        return None, "label_text_mismatch"
    return None, "invalid_format"


def evaluate_prediction(prediction: object, ground_truth: str, choices: list[dict]) -> dict:
    """Return validity and correctness for one multiple-choice prediction.

    Accept A/a, A., A), (A), [A], an exact choice text, or A. <choice text>;
    an optional leading 'Answer:' is allowed. Text comparison collapses
    whitespace and ignores case, but does not guess synonyms or extract a
    letter from explanations/multiple answers. Numeric indices are invalid.

    Invalid predictions return is_valid=False, is_correct=False, and an error
    code. Invalid reference data raises ValueError instead of being scored.
    """
    options = _options(choices)
    expected, reference_error = _parse_answer(ground_truth, options)
    if reference_error:
        raise ValueError(f"Invalid ground truth ({reference_error}): {ground_truth!r}")
    label, error = _parse_answer(prediction, options)
    return {
        "prediction": prediction, "prediction_label": label,
        "ground_truth": ground_truth, "ground_truth_label": expected,
        "is_valid": error is None, "is_correct": error is None and label == expected,
        "error": error,
    }


def _read_records(path: Path, required: tuple[str, ...] = ()) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix.lower() == ".csv":
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            if not fields or len(fields) != len(set(fields)):
                raise ValueError(f"{path}: missing or duplicate CSV headers")
            if not set(required).issubset(fields):
                raise ValueError(f"{path}: CSV requires {', '.join(required)} columns")
            records = list(reader)
            if any(None in row for row in records):
                raise ValueError(f"{path}: CSV row has more values than header columns")
            return records
        if path.suffix.lower() == ".jsonl":
            records = []
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError as error:
                    raise ValueError(f"{path}:{number}: invalid JSON") from error
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{number}: expected a JSON object")
                records.append(row)
            return records
    raise ValueError(f"{path}: expected a .csv or .jsonl file")


def _index_records(records: list[dict], required: tuple[str, ...], name: str) -> dict[str, dict]:
    indexed = {}
    for number, row in enumerate(records, 1):
        if any(field not in row for field in required):
            raise ValueError(f"{name} row {number}: required fields are {', '.join(required)}")
        qid = row.get("question_id")
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"{name} row {number}: question_id must be a nonempty string")
        if qid in indexed:
            raise ValueError(f"{name}: duplicate question_id {qid!r}")
        indexed[qid] = row
    return indexed


def read_predictions(path: Path | str) -> dict[str, object]:
    """Read question_id/prediction records; duplicate IDs are a file error."""
    path = Path(path)
    records = _read_records(path, required=("question_id", "prediction"))
    indexed = _index_records(records, ("question_id", "prediction"), "Predictions")
    return {qid: row["prediction"] for qid, row in indexed.items()}


def evaluate_predictions(
    predictions_path: Path | str, questions_path: Path | str = DEFAULT_QUESTIONS,
) -> dict:
    """Score all reference questions, including missing/invalid predictions.

    Questions must be the JSONL reader/subset export, with question_id, choices,
    and answer. CSV predictions can be a Google Sheets export with extra columns.
    Accuracy is correct / total (0..1); invalid and missing are not excluded.
    'incorrect' includes every non-correct answer; 'missing' is part of 'invalid'.
    """
    questions_path = Path(questions_path)
    if questions_path.suffix.lower() != ".jsonl":
        raise ValueError("Questions must be a .jsonl export containing choices and answer")
    questions = _index_records(
        _read_records(questions_path), ("question_id", "choices", "answer"), "Questions",
    )
    if not questions:
        raise ValueError("Reference question set is empty")
    predictions = read_predictions(predictions_path)
    unknown = set(predictions) - set(questions)
    if unknown:
        raise ValueError(f"Unknown prediction question IDs: {', '.join(sorted(unknown))}")
    results = []
    for qid, question in questions.items():
        try:
            score = evaluate_prediction(predictions.get(qid), question["answer"], question["choices"])
        except ValueError as error:
            raise ValueError(f"{qid}: {error}") from error
        results.append({"question_id": qid, "video_id": question.get("video_id"),
                        "dimension": question.get("dimension"), **score})
    total = len(results)
    correct = sum(row["is_correct"] for row in results)
    invalid = sum(not row["is_valid"] for row in results)
    return {
        "summary": {
            "total": total, "correct": correct, "incorrect": total - correct,
            "valid": total - invalid, "invalid": invalid,
            "missing": sum(row["error"] == "missing_prediction" for row in results),
            "accuracy": correct / total,
        },
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True,
                        help="CSV/JSONL with question_id and prediction fields")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--out", type=Path, help="Save full report as JSON; otherwise print it")
    args = parser.parse_args()
    try:
        report = evaluate_predictions(args.predictions, args.questions)
        if args.out:
            if args.out.resolve() in {args.predictions.resolve(), args.questions.resolve()}:
                raise ValueError("Output path must differ from the input files")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(json.dumps(report["summary"] if args.out else report, indent=2, ensure_ascii=False))
    if args.out:
        print(f"Saved: {args.out.resolve()}")


if __name__ == "__main__":
    main()
