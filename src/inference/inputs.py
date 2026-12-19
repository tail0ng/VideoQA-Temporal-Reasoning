"""Read TempCompass questions and preserve the preprocessing manifest's image order."""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src.preprocessing import CROP_NAMES, NUM_FRAMES


@dataclass(frozen=True)
class Question:
    question_id: str
    video_id: str
    category: str
    question: str
    options: dict[str, str]
    video_path: str = ""
    pair_id: str = ""


def parse_question(row: dict) -> Question:
    """Accept labeled options in the question, a separate JSON object/list, or pilot40 choices."""
    row = {key.strip().lower().replace(" ", "_"): value for key, value in row.items()}
    question = row["question"].strip()
    options = row.get("options")
    if options is None:
        options = row.get("choices")
    if isinstance(options, str) and options.strip():
        options = json.loads(options)
    if not options:
        question, *lines = question.splitlines()
        options = [line.strip() for line in lines if line.strip()]
    if isinstance(options, list):
        choices = {}
        for index, line in enumerate(options):
            if isinstance(line, dict):
                key = str(line.get("label", "")).strip()
                value = str(line.get("text", "")).strip()
            else:
                match = re.fullmatch(r"([A-Z])[.)]\s*(.+)", line.strip())
                key, value = match.groups() if match else (chr(65 + index), line)
            if key in choices:
                raise ValueError(f"Duplicate option {key}")
            choices[key] = value
        options = choices
    if not isinstance(options, dict) or len(options) < 2:
        raise ValueError("Expected at least two answer choices")
    for key, value in options.items():
        if not re.fullmatch("[A-Z]", key) or not isinstance(value, str) or not value.strip():
            raise ValueError(f"Invalid choice {key!r}")
    video_id = str(row["video_id"]).strip()
    question_id = str(row["question_id"]).strip()
    if not question or not question_id or not re.fullmatch(r"[\w-]+", video_id):
        raise ValueError("Missing question or invalid question_id/video_id")
    raw_category = row.get("category") if row.get("category") is not None else row.get("dimension")
    if not isinstance(raw_category, str) or not raw_category.strip():
        raise ValueError("Missing question category/dimension")
    category = raw_category.strip().lower().replace(" ", "_")
    if category == "order":
        category = "event_order"
    return Question(
        question_id,
        video_id,
        category,
        question,
        options,
        row.get("video_path") or "",
        row.get("pair_id") or row.get("selection_pair_id") or "",
    )


def read_questions(path: Path, *, main: bool = False, full: bool = False) -> list[Question]:
    """Read a flat JSON array, JSONL or CSV exported from Samples."""
    if main and full:
        raise ValueError("Choose at most one of main=True or full=True")
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as source:
        if path.suffix.lower() == ".csv":
            rows = csv.DictReader(source)
        elif path.suffix.lower() == ".jsonl":
            rows = (json.loads(line) for line in source if line.strip())
        else:
            rows = json.load(source)
        questions = [parse_question(row) for row in rows]
    if not questions or len({q.question_id for q in questions}) != len(questions):
        raise ValueError("Supply a nonempty list of unique question IDs")
    if main:
        check_main_split(questions)
    elif full:
        check_full_split(questions)
    return questions


MAIN_COUNTS = {"attribute_change": 20, "event_order": 20}
FULL_COUNTS = {
    "action": 338,
    "speed": 317,
    "direction": 335,
    "attribute_change": 288,
    "event_order": 302,
}


def check_main_split(questions: list[Question]) -> None:
    if Counter(q.category for q in questions) != MAIN_COUNTS:
        raise ValueError("Main requires 20 Attribute Change and 20 Event Order questions")


def check_full_split(questions: list[Question]) -> None:
    counts = Counter(q.category for q in questions)
    if counts != FULL_COUNTS:
        raise ValueError(
            f"Full TempCompass requires exact 5-dimension counts {FULL_COUNTS}, got {dict(counts)}"
        )


@dataclass(frozen=True)
class Frame:
    path: Path
    role: str
    timestamp: float


def read_manifest(path: Path) -> dict[str, list[Frame]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    roles = ("full", *CROP_NAMES)
    if len(data["A"]) != NUM_FRAMES or len(data["B"]) != NUM_FRAMES * len(roles):
        raise ValueError("Expected 12 full frames and 48 crops")
    frames = []
    previous = -1
    seen_indices = set()
    for index, full in enumerate(data["A"]):
        start = index * len(roles)
        group = data["B"][start : start + len(roles)]
        if group[0] != full:
            raise ValueError(f"A/B disagree on full frame {index}")
        decoded = full.get("decoded_frame_index")
        if decoded is not None:
            if decoded in seen_indices:
                raise ValueError(f"Duplicate decoded frame {decoded}")
            seen_indices.add(decoded)
        seconds = full.get("reported_timestamp_s")
        if seconds is None or not math.isfinite(seconds) or seconds <= previous:
            seconds = full["target_timestamp_s"]
        if not math.isfinite(seconds) or seconds <= previous:
            raise ValueError(f"Invalid timestamp at sample {index}")
        previous = seconds
        for entry, role in zip(group, roles):
            if entry["sample_index"] != index or entry["role"] != role:
                raise ValueError(f"Unexpected manifest order at sample {index}")
            for key in ("target_timestamp_s", "reported_timestamp_s", "decoded_frame_index"):
                if entry.get(key) != full.get(key):
                    raise ValueError(f"Inconsistent {key} at sample {index}")
            frames.append(Frame(path.parent / entry["image_path"], role, seconds))
    return {"A": frames[:: len(roles)], "B": frames}
