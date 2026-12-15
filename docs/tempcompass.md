# TempCompass data preparation

## Scope from the proposal

The experiment uses the multiple-choice task only: 1,580 questions across
410 processed video variants and five temporal dimensions. Preserve original
video IDs, source/variant relationships, option order, and ground-truth answers.
The expected question counts are action 338, speed 317, direction 335,
attribute_change 288, and order 302 (proposal, section 7.2.2).

## Download and organization

The downloader uses the official
[TempCompass repository](https://github.com/llyx97/TempCompass) at commit
`e1b463166400633e6061962d890a9ae85db29f70` for questions, metadata, and license.
Processed videos come from the
[Hugging Face mirror linked by the authors](https://huggingface.co/datasets/lmms-eval/TempCompass)
at commit `c8a67d88a3bc6fd4b2f9ae2f9e112668fbe05722`. No raw-video reconstruction
or question generation is needed. The video archive is 418,421,516 bytes;
allow about 810 MiB for the archive, extracted videos, and annotations.

Run from the repository root. Use Python 3.11 in the repository's `.venv`.
On Windows replace `.venv/bin/python` with `.venv\Scripts\python.exe`.

```bash
# Download, validate all answers/counts, and decode every video frame.
.venv/bin/python -m src.data.prepare_tempcompass --check-videos

# Repeat from checksum-verified cached downloads without network access.
.venv/bin/python -m src.data.prepare_tempcompass --offline

# Lightweight annotation-only preparation, without downloading videos.
.venv/bin/python -m src.data.prepare_tempcompass --annotations-only
```

`--root PATH` changes the data directory. Preparation verifies the pinned
SHA-256 of every download, checks exact video coverage in the ZIP, and rejects
invalid options or answers and unexpected multiple-choice counts. A corrupt
cache is downloaded again; offline mode fails instead. `.part` files are not
treated as completed downloads. Every full run extracts videos again from the
verified archive, repairing modified local copies.

```text
data/tempcompass/
|-- raw/
|   |-- LICENSE
|   |-- meta_info.json
|   `-- questions/
|       |-- multi-choice.json
|       |-- yes_no.json
|       |-- caption_matching.json
|       `-- captioning.json
|-- archives/tempcompass_videos.zip
|-- videos/<video_id>.mp4               # 410 released variants
`-- processed/
    |-- multi-choice.jsonl             # 1,580 normalized multiple-choice rows
    |-- provenance.json                # URLs, revisions, hashes, counts, notes
    `-- videos.jsonl                    # created with --check-videos
```

All these files are ignored by Git. The original four task annotations are
retained; the experiment reader/export handles multiple-choice only. Upstream
describes the data as academic research only under CC BY-NC 4.0; preserve its
license and attribution when using or sharing it.

## Reader and export

```bash
# Preview one question, with a summary of the complete selection.
.venv/bin/python -m src.data.tempcompass --limit 1

# Filter by exact variant ID and/or temporal dimension.
.venv/bin/python -m src.data.tempcompass --video-id 1034419625_reverse --dimension direction

# Export every selected row; --limit controls the preview only.
.venv/bin/python -m src.data.tempcompass --dimension order --out data/tempcompass/processed/order.jsonl --limit 0

# Read annotations when videos have not been downloaded.
.venv/bin/python -m src.data.tempcompass --annotations-only --limit 1
```

```python
from pathlib import Path
from src.data.tempcompass import iter_questions

root = Path("data/tempcompass")
for row in iter_questions(root, dimension="direction"):
    video = root / row["video_path"]
    print(row["video_id"], video, row["question"])
    for choice in row["choices"]:
        print(choice["label"], choice["text"])
    print(row["answer_label"], row["answer_text"])
```

The reader requires each selected video file to exist and be nonempty by
default; use `require_videos=False` for annotation-only Python workflows.
Only preparation with `--check-videos` validates decoding. A successful full
decode requires at least 12 frames, positive finite FPS, and agreement between
reported and decoded frame counts. `videos.jsonl` records actual resolution,
FPS, frame counts, estimated duration, file size, and SHA-256. Reported FPS and
duration remain decoder estimates, especially for variable frame rate videos.

## Normalized row contract

| Field | Meaning |
| --- | --- |
| `question_id` | Derived stable `<video_id>:<dimension>:<question_index>`; not an upstream ID |
| `question_index` | Zero-based index in the original video/dimension question list |
| `video_id` | Exact released variant ID; never strip its suffix for video lookup |
| `video_path` | `videos/<video_id>.mp4`, relative to the dataset root |
| `source_video_ids` | One or two upstream source IDs derived from processing names |
| `source_group_id` | Shared processing group name, before the variant suffix |
| `variant` | `original`, `reverse`, `concat_0..2`, or `order_0..2` |
| `dimension` | `action`, `speed`, `direction`, `attribute_change`, or `order` |
| `dimension_type` | Original metadata subtype, or `null` when not provided |
| `temporal_metadata` | Original per-dimension metadata object, or `null` |
| `question` | Question text with the choice lines removed |
| `choices` | Ordered list of `{label, text}`; between two and four options |
| `answer` | Unmodified original ground-truth string |
| `answer_label`, `answer_index`, `answer_text` | Parsed correct label, zero-based index, and text |
| `raw_question` | Unmodified original prompt, including options |

For example, `1034419625_reverse:direction:0` has answer label `B`, index `1`,
and text `moving from right to left`. Choice order varies between paraphrases;
never deduplicate by question text or assume the same letter across variants.

Naming follows upstream `utils/process_videos.py`: reverse variants share one
source, speed concatenations use `<id>_concat_<0|1|2>`, and event combinations
use `<id1>_<id2>_<0|1|2>`. Both source IDs are retained for event combinations.
`source_group_id` is a processing group, not a completed statistical cluster:
different groups can reuse a source ID. Defining connected source clusters,
valid conflicting question pairs, or experimental subsets is a later step.

The released annotations have three `order` questions with null temporal
metadata; all 302 `order` questions lack a subtype. These remain present with
null fields. Two option lines use `C.Both...` without a space; the parser
accepts optional whitespace after the label while preserving the raw prompt.
It still rejects duplicate/missing labels and an answer that does not match a
choice's label **and** text. No answers or metadata are guessed or repaired.

## Validation

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m src.preprocessing.run --video data/tempcompass/videos/1034419625.mp4 --out outputs/tempcompass-smoke/1034419625
```

The initial preparation checked all 410 videos by decoding every frame and
exported all 1,580 questions with the proposal's dimension counts. The existing
preprocessing pipeline produced 12 full-frame images plus 48 crops for the real
sample above. Unit tests cover reordered/variable-length choices, exact answer
matching, null metadata, source naming, missing files, checksum failures, and
archive coverage/path rejection. No model inference is part of this step.
