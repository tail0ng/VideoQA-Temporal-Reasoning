"""Select a fixed 40-question TempCompass subset, retaining 20 contrast pairs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

from .tempcompass import DEFAULT_ROOT, iter_questions, summarize, write_jsonl

RULE_VERSION = "tempcompass-pilot40-v1"
DIMENSIONS = ("attribute_change", "order")
VARIANTS = {"attribute_change": ("original", "reverse"), "order": ("order_1", "order_2")}
PAIRS_PER_DIMENSION = 10


def normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def compatible(left: dict, right: dict) -> bool:
    """Match content, not choice labels or the index of a paraphrase alone."""
    return (
        left["video_id"] != right["video_id"]
        and normalize(left["question"]) == normalize(right["question"])
        and sorted(normalize(c["text"]) for c in left["choices"])
        == sorted(normalize(c["text"]) for c in right["choices"])
        and normalize(left["answer_text"]) != normalize(right["answer_text"])
    )


def group_rank(dimension: str, group: str) -> tuple[str, str]:
    key = f"{RULE_VERSION}:{dimension}:{group}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest(), group


def select_subset(rows: list[dict], *, pairs_per_dimension: int = PAIRS_PER_DIMENSION) -> tuple:
    """Choose one complete pair per source group, independently of input ordering.

    Fail instead of filling the quota with unpaired questions if there are not
    enough eligible groups. The CLI always uses ten pairs per dimension.
    """
    if pairs_per_dimension < 1:
        raise ValueError("pairs_per_dimension must be positive")
    groups = defaultdict(list)
    for row in rows:
        if row["dimension"] in DIMENSIONS:
            groups[(row["dimension"], row["source_group_id"])].append(row)
    selected, pairs, eligible_counts = [], [], {}
    for dimension in DIMENSIONS:
        left_variant, right_variant = VARIANTS[dimension]
        candidates = {}
        for (dim, group), members in groups.items():
            if dim != dimension:
                continue
            left = [r for r in members if r["variant"] == left_variant]
            right = [r for r in members if r["variant"] == right_variant]
            matches = [(a, b) for a in left for b in right if compatible(a, b)]
            if matches:
                candidates[group] = min(matches, key=lambda pair: (
                    pair[0]["question_index"], pair[1]["question_index"],
                    pair[0]["question_id"], pair[1]["question_id"],
                ))
        eligible_counts[dimension] = len(candidates)
        if len(candidates) < pairs_per_dimension:
            raise ValueError(
                f"{dimension}: need {pairs_per_dimension} eligible source groups, "
                f"found {len(candidates)}; refusing to split pairs"
            )
        for group in sorted(candidates, key=lambda g: group_rank(dimension, g))[:pairs_per_dimension]:
            left, right = candidates[group]
            pair_id = f"{RULE_VERSION}:{dimension}:{group}"
            for row, partner in ((left, right), (right, left)):
                selected.append({**row, "selection_pair_id": pair_id,
                                 "paired_question_id": partner["question_id"]})
            pairs.append({
                "pair_id": pair_id, "dimension": dimension, "source_group_id": group,
                "source_video_ids": left["source_video_ids"],
                "question_ids": [left["question_id"], right["question_id"]],
                "video_ids": [left["video_id"], right["video_id"]],
                "variants": [left["variant"], right["variant"]],
                "rank_sha256": group_rank(dimension, group)[0],
            })
    ids = [r["question_id"] for r in selected]
    if len(ids) != len(set(ids)):
        raise ValueError("Selection contains duplicate question IDs")
    return selected, pairs, eligible_counts


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = ["question_id", "selection_pair_id", "paired_question_id", "dimension",
              "dimension_type", "source_group_id", "video_id", "variant", "video_path",
              "question", "A", "B", "C", "D", "answer_label", "answer_text"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            record = {key: row[key] for key in fields if key in row}
            record.update({c["label"]: c["text"] for c in row["choices"]})
            writer.writerow(record)


def create_subset(root: Path, out: Path) -> dict:
    rows = list(iter_questions(root))
    selected, pairs, eligible_counts = select_subset(rows)
    input_hashes = {
        path: hashlib.sha256((root / path).read_bytes()).hexdigest()
        for path in ("raw/questions/multi-choice.json", "raw/meta_info.json")
    }
    manifest = {
        "rule_version": RULE_VERSION,
        "rules": {
            "pairs_per_dimension": PAIRS_PER_DIMENSION,
            "required_variants": VARIANTS,
            "pair_matching": "same normalized question and option-text multiset; different answer text",
            "text_normalization": "collapse whitespace, then Unicode casefold; ignore choice labels",
            "within_group_order": ["left.question_index", "right.question_index",
                                   "left.question_id", "right.question_id"],
            "group_order": "ascending SHA256(UTF8(rule_version + ':' + dimension + ':' + source_group_id)), then source_group_id",
            "fallback": "fail if fewer than ten eligible groups in either dimension",
        },
        "input_sha256": input_hashes,
        "eligible_source_groups": eligible_counts,
        "summary": {**summarize(selected), "pairs": len(pairs),
                    "pairs_by_dimension": dict(Counter(p["dimension"] for p in pairs))},
        "question_ids": [r["question_id"] for r in selected],
        "pairs": pairs,
    }
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "questions.jsonl", selected)
    write_csv(out / "questions.csv", selected)
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, help="Default: <root>/subsets/pilot40_v1")
    args = parser.parse_args()
    out = args.out if args.out is not None else args.root / "subsets/pilot40_v1"
    try:
        manifest = create_subset(args.root, out)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(json.dumps(manifest["summary"], indent=2))
    print(f"Saved: {out.resolve()}")


if __name__ == "__main__":
    main()
