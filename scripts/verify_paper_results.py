"""Verify the checked-in full TempCompass results against the paper claims."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experimental_result_sheets" / "gpu_bf16_tempcompass_full_v1"
CONFIGS = ("A", "B", "C_prime", "T", "S")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def verify() -> dict[str, object]:
    by_question = read_csv(RESULTS / "by_question.csv")
    summary = read_csv(RESULTS / "summary.csv")
    paired = read_csv(RESULTS / "paired_comparisons.csv")
    contrast = read_csv(RESULTS / "contrast_pairs_summary.csv")
    predictions = read_csv(RESULTS / "run" / "predictions.csv")
    resources = read_csv(RESULTS / "run" / "resource_usage.csv")
    checkpoint = json.loads((RESULTS / "run" / "checkpoint_status.json").read_text(encoding="utf-8"))
    run_config = json.loads((RESULTS / "run" / "run_config.json").read_text(encoding="utf-8"))

    require(len(by_question) == 1580, "by_question.csv must contain 1,580 rows")
    require(len({row["question_id"] for row in by_question}) == 1580, "duplicate question IDs")
    require(len(predictions) == 7900, "predictions.csv must contain 7,900 rows")
    require(len(resources) == 7900, "resource_usage.csv must contain 7,900 rows")
    require(checkpoint["complete"] is True and checkpoint["finished_rows"] == 7900, "checkpoint incomplete")

    require(run_config["model_id"] == "Qwen/Qwen2.5-VL-7B-Instruct", "unexpected model")
    require(run_config["revision"] == "cc594898137f460bfe9f0759e9844b3ce807cfb5", "unexpected revision")
    require(run_config["precision"] == "torch.bfloat16", "unexpected precision")
    require(run_config["configs"] == list(CONFIGS), "unexpected configuration list")

    for config in CONFIGS:
        correct = sum(row[f"correct_{config}"] == "True" for row in by_question)
        valid = sum(row[f"valid_{config}"] == "True" for row in by_question)
        summary_row = next(
            row for row in summary if row["config"] == config and row["scope"] == "overall"
        )
        require(int(summary_row["n"]) == 1580, f"{config}: summary n mismatch")
        require(int(summary_row["correct"]) == correct, f"{config}: summary correct mismatch")
        require(int(summary_row["valid"]) == valid, f"{config}: summary valid mismatch")
        require(
            math.isclose(float(summary_row["accuracy"]), correct / 1580, abs_tol=1e-6),
            f"{config}: summary accuracy mismatch",
        )

    require(
        sum(row["status_T"] == "invalid_answer" for row in by_question) == 1,
        "T must have exactly one invalid answer",
    )
    require(
        sum(row["status_T"] == "ok" for row in by_question) == 1579,
        "T must have 1,579 valid rows",
    )

    summary_by_config = {
        row["config"]: row for row in summary if row["scope"] == "overall"
    }
    require(
        summary_by_config["C_prime"]["token_match_rate"] == "1.0",
        "C_prime token-match rate must be 100%",
    )
    require(
        sum(row["token_match_C_prime"] == "True" for row in by_question) == 1580,
        "C_prime token matching must cover all questions",
    )

    paired_index = {
        (row["comparison"], row["scope"]): row for row in paired
    }
    expected_paired = {
        ("B_minus_A", "overall"): (-1.519, 44, 68, 0.029302),
        ("B_minus_C_prime", "overall"): (-2.089, 51, 84, 0.005683),
        ("C_prime_minus_A", "overall"): (0.57, 45, 36, 0.374174),
    }
    for key, expected in expected_paired.items():
        row = paired_index[key]
        actual = (
            float(row["delta_pp"]),
            int(row["left_only"]),
            int(row["right_only"]),
            float(row["mcnemar_exact_p"]),
        )
        require(all(math.isclose(a, e, abs_tol=1e-6) for a, e in zip(actual, expected)), f"{key}: mismatch")

    require(len(contrast) == 15, "contrast summary must contain 15 config/aspect rows")
    require(
        sum(int(row["total_pairs"]) for row in contrast if row["config"] == "C_prime") == 338,
        "C_prime contrast-pair total mismatch",
    )
    contrast_index = {
        (row["dimension"], row["config"]): row for row in contrast
    }
    require(
        int(contrast_index[("attribute_change", "C_prime")]["both_correct"]) == 92,
        "Attribute Change C_prime pair count mismatch",
    )
    require(
        int(contrast_index[("event_order", "C_prime")]["both_correct"]) == 52,
        "Event Order C_prime pair count mismatch",
    )

    return {
        "questions": len(by_question),
        "prediction_rows": len(predictions),
        "resource_rows": len(resources),
        "config_accuracy": {
            config: {
                "correct": sum(row[f"correct_{config}"] == "True" for row in by_question),
                "accuracy": round(
                    sum(row[f"correct_{config}"] == "True" for row in by_question) / 1580,
                    6,
                ),
            }
            for config in CONFIGS
        },
        "invalid_T": sum(row["status_T"] == "invalid_answer" for row in by_question),
        "contrast_pairs": 338,
        "verified": True,
    }


def main() -> None:
    print(json.dumps(verify(), indent=2))


if __name__ == "__main__":
    main()
