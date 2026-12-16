"""Read the released nested TempCompass multiple-choice annotations."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from typing import Iterator

DIMENSIONS = ("action", "speed", "direction", "attribute_change", "order")
EXPECTED_COUNTS = dict(zip(DIMENSIONS, (338, 317, 335, 288, 302)))
DEFAULT_ROOT = Path("data/tempcompass")
OPTION = re.compile(r"^([A-D])\.\s*(\S.*)$")


def video_identity(video_id: str) -> dict:
    """Interpret the naming rules in upstream utils/process_videos.py."""
    if re.fullmatch(r"\d+", video_id):
        sources, group, variant = [video_id], video_id, "original"
    elif match := re.fullmatch(r"(\d+)_reverse", video_id):
        sources, group, variant = [match[1]], match[1], "reverse"
    elif match := re.fullmatch(r"(\d+)_concat_([012])", video_id):
        sources, group, variant = [match[1]], match[1], f"concat_{match[2]}"
    elif match := re.fullmatch(r"(\d+)_(\d+)_([012])", video_id):
        sources = [match[1], match[2]]
        group, variant = f"{match[1]}_{match[2]}", f"order_{match[3]}"
    else:
        raise ValueError(f"Unrecognized or unsafe video ID: {video_id!r}")
    return {"source_video_ids": sources, "source_group_id": group, "variant": variant}


def parse_question(raw: dict) -> dict:
    """Split options without reordering them; match the complete reference answer."""
    if not isinstance(raw, dict):
        raise ValueError("Question entry must be an object")
    question, answer = raw.get("question"), raw.get("answer")
    if not isinstance(question, str) or not isinstance(answer, str):
        raise ValueError("question and answer must be strings")
    lines = [line.strip() for line in question.strip().splitlines() if line.strip()]
    if not lines or not lines[0] or OPTION.fullmatch(lines[0]):
        raise ValueError("Missing question text")
    choices = []
    for line in lines[1:]:
        match = OPTION.fullmatch(line)
        if not match:
            raise ValueError(f"Malformed choice: {line!r}")
        choices.append({"label": match[1], "text": match[2].strip()})
    if not 2 <= len(choices) <= 4:
        raise ValueError("Expected 2 to 4 choices")
    if [c["label"] for c in choices] != list("ABCD"[:len(choices)]):
        raise ValueError("Choices must have consecutive, unique labels starting at A")
    reference = OPTION.fullmatch(answer.strip())
    matches = [i for i, c in enumerate(choices)
               if reference and (reference[1], reference[2].strip()) == (c["label"], c["text"])]
    if len(matches) != 1:
        raise ValueError(f"Reference answer does not match exactly one choice: {answer!r}")
    index = matches[0]
    return {
        "question": lines[0], "choices": choices,
        "answer": answer, "answer_label": choices[index]["label"],
        "answer_index": index, "answer_text": choices[index]["text"],
        "raw_question": question,
    }


def iter_questions(
    root: Path | str = DEFAULT_ROOT, *, dimension: str | None = None,
    video_id: str | None = None, require_videos: bool = True,
) -> Iterator[dict]:
    """Yield JSON-serializable rows; video_path is relative to the dataset root.

    question_index is zero-based within the original video/dimension list. The
    derived question_id remains stable when filtering and does not merge prompts.
    """
    root = Path(root)
    if dimension is not None and dimension not in DIMENSIONS:
        raise ValueError(f"Unknown dimension: {dimension}")
    annotations = json.loads((root / "raw/questions/multi-choice.json").read_text(encoding="utf-8"))
    metadata = json.loads((root / "raw/meta_info.json").read_text(encoding="utf-8"))
    if not isinstance(annotations, dict) or not isinstance(metadata, dict):
        raise ValueError("Annotations and metadata must be objects keyed by video ID")
    if video_id is not None and video_id not in annotations:
        raise ValueError(f"Unknown video ID: {video_id}")
    for vid, dimensions in annotations.items():
        if video_id is not None and vid != video_id:
            continue
        identity = video_identity(vid)
        if not isinstance(dimensions, dict) or set(dimensions) - set(DIMENSIONS):
            raise ValueError(f"{vid}: invalid temporal dimensions")
        if dimension is not None and not dimensions.get(dimension):
            continue
        video_path = Path("videos") / f"{vid}.mp4"
        if require_videos and (not (root / video_path).is_file() or (root / video_path).stat().st_size == 0):
            raise FileNotFoundError(f"Missing or empty video: {root / video_path}")
        for dim, entries in dimensions.items():
            if dimension is not None and dim != dimension:
                continue
            if entries is None:
                continue
            if not isinstance(entries, list):
                raise ValueError(f"{vid}/{dim}: questions must be a list or null")
            for index, raw in enumerate(entries):
                context = f"{vid}/{dim}/{index}"
                try:
                    details = metadata[vid]["eval_dim"][dim]
                    if details is not None and not isinstance(details, dict):
                        raise ValueError("Temporal metadata must be an object or null")
                    subtype = details.get("type") if details else None
                    if subtype is not None and not isinstance(subtype, str):
                        raise ValueError("Temporal metadata type must be a string or null")
                    parsed = parse_question(raw)
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"{context}: {error}") from error
                yield {
                    "question_id": f"{vid}:{dim}:{index}", "question_index": index,
                    "video_id": vid, "video_path": video_path.as_posix(),
                    **identity, "dimension": dim, "dimension_type": subtype,
                    "temporal_metadata": details, **parsed,
                }


def summarize(rows: list[dict]) -> dict:
    return {
        "questions": len(rows), "videos": len({r["video_id"] for r in rows}),
        "questions_by_dimension": dict(sorted(Counter(r["dimension"] for r in rows).items())),
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dimension", choices=DIMENSIONS)
    parser.add_argument("--video-id")
    parser.add_argument("--out", type=Path, help="Export every selected row as JSONL")
    parser.add_argument("--limit", type=int, default=3, help="Preview rows (default: 3); does not limit export")
    parser.add_argument("--annotations-only", action="store_true", help="Allow missing local videos")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    try:
        rows = list(iter_questions(args.root, dimension=args.dimension, video_id=args.video_id,
                                   require_videos=not args.annotations_only))
        if args.out:
            write_jsonl(args.out, rows)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(json.dumps(summarize(rows), ensure_ascii=False, indent=2))
    for row in rows[:args.limit]:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
