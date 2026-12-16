"""Join the pilot40 sheets and compare A, B and C′ on the same question IDs."""
import argparse
import csv
from pathlib import Path

from .evaluate import _index_records, _read_records


CONFIGS = ("A", "B", "C_prime")
CATEGORIES = ("Attribute Change", "Event Order")
MAX_TOKEN_ERROR = 0.05
RESOURCE_FIELDS = (
    "visual_tokens", "preprocessing_time_s", "processor_time_s", "inference_time_s",
    "peak_vram_mib", "inference_device", "batch_id", "batch_size", "latency_scope",
)


def _index(rows, samples):
    indexed = {}
    for row in rows:
        qid, config = row["question_id"], row["configuration"]
        key = (qid, config)
        if key in indexed:
            raise ValueError(f"Duplicate result for {key}")
        if qid not in samples or config not in CONFIGS:
            raise ValueError(f"Unknown question or configuration: {key}")
        if any(row[k] != samples[qid][k] for k in ("video_id", "category")):
            raise ValueError(f"Result disagrees with Samples for {key}")
        if row.get("inference_run_id") and row["inference_run_id"] != row["run_id"]:
            raise ValueError(f"Different inference run for {key}")
        indexed[key] = row
    return indexed


def _summary(run_id, category, groups):
    paired = [g for g in groups if g["B"]["eligible"]]
    n = len(paired)
    a, b, c = (sum(g[k]["is_correct"] == "true" for g in paired) for k in CONFIGS)
    errors = [g["C_prime"]["token_match_relative_error"] for g in groups]
    measured = [e for e in errors if e is not None]
    matched = sum(e <= MAX_TOKEN_ERROR for e in measured)
    return dict(
        run_id=run_id, category=category, reference_samples=len(groups), valid_samples=n,
        correct_A=a, correct_B=b, correct_C_prime=c,
        accuracy_A=a / n if n else None, accuracy_B=b / n if n else None,
        accuracy_C_prime=c / n if n else None,
        delta_B_minus_A_pp=100 * (b - a) / n if n else None,
        delta_B_minus_C_prime_pp=100 * (b - c) / n if n else None,
        token_pairs_measured=len(measured), token_pairs_matched=matched,
        token_match_rate=matched / len(measured) if measured else None,
        max_token_relative_error=max(measured, default=None),
    )


def _write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: str(v).lower() if isinstance(v, bool) else v for k, v in row.items()})


def export_paired(root: Path) -> list[dict]:
    """Use the evaluator's per-answer scores, keeping invalid completed answers as wrong."""
    samples = _index_records(
        _read_records(root / "pilot40_samples.csv"),
        ("question_id", "video_id", "category", "ground_truth"), "Samples",
    )
    if not samples:
        raise ValueError("Empty Samples sheet")
    if any(s["category"] not in CATEGORIES for s in samples.values()):
        raise ValueError("Unknown pilot40 category")
    keys = ("run_id", "configuration", "question_id", "video_id", "category", "status")
    predictions = _index(_read_records(
        root / "pilot40_predictions.csv", keys + ("prediction", "is_correct", "is_valid"),
    ), samples)
    resources = _index(_read_records(
        root / "pilot40_resource_usage.csv", keys + ("visual_tokens",),
    ), samples)
    runs = {(r["run_id"], r.get("profile", "")) for r in (*predictions.values(), *resources.values())}
    if len(runs) != 1:
        raise ValueError("Expected one run_id and profile across both sheets")
    run_id, profile = runs.pop()
    if not run_id:
        raise ValueError("Missing run_id")

    groups = []
    for qid, sample in samples.items():
        group = {}
        reasons = []
        for config in CONFIGS:
            pred = predictions.get((qid, config), {})
            usage = resources.get((qid, config), {})
            status = pred.get("status", "missing")
            resource_status = usage.get("status", "missing")
            if status != "completed":
                reasons.append(f"{config} prediction {status}")
            elif (pred["is_valid"], pred["is_correct"]) not in {
                ("true", "true"), ("true", "false"), ("false", "false"),
            }:
                raise ValueError(f"Missing or inconsistent score for {qid} {config}")
            if resource_status != "completed":
                reasons.append(f"{config} resources {resource_status}")
            group[config] = dict(
                run_id=run_id, profile=profile, question_id=qid, video_id=sample["video_id"],
                category=sample["category"], configuration=config, ground_truth=sample["ground_truth"],
                prediction=pred.get("prediction"), is_valid=pred.get("is_valid"),
                is_correct=pred.get("is_correct"), error=pred.get("error"),
                status=status, resource_status=resource_status,
                **{k: usage.get(k) for k in RESOURCE_FIELDS},
                token_match_relative_error=None, token_match_pass=None,
            )
        b, c = (int(group[k]["visual_tokens"] or 0) for k in ("B", "C_prime"))
        if b > 0 and c > 0:
            error = abs(c - b) / b
            group["C_prime"].update(
                token_match_relative_error=error, token_match_pass=error <= MAX_TOKEN_ERROR,
            )
            if error > MAX_TOKEN_ERROR:
                reasons.append("B/C_prime token mismatch")
        else:
            reasons.append("Missing or invalid B/C_prime token count")
        for row in group.values():
            row.update(eligible=not reasons, exclusion_reason="; ".join(reasons))
        groups.append(group)

    summary = [_summary(run_id, "Overall", groups)]
    for category in CATEGORIES:
        selected = [g for g in groups if g["A"]["category"] == category]
        summary.append(_summary(run_id, category, selected))
    _write(root / "pilot40_results.csv", [row for g in groups for row in g.values()])
    _write(root / "pilot40_paired_summary.csv", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("experimental_result_sheets"))
    args = parser.parse_args()
    for row in export_paired(args.root):
        print(row)
