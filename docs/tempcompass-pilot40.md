# Fixed 40-question TempCompass subset

Rule version: `tempcompass-pilot40-v1`.

The subset contains exactly 20 Attribute Change questions (`attribute_change`)
and 20 Event Order questions (`order`). Each dimension contributes ten complete
contrast pairs from ten different processing groups. There are no unpaired
questions. Selection uses only annotations and source relationships, with no
model predictions or accuracy-based filtering.

## Fixed selection rules

1. Read the released multiple-choice questions with `iter_questions()`. Keep the
   original question IDs, video IDs, choice order, answers, and raw prompts.
2. Group questions by `(dimension, source_group_id)`.
3. Attribute Change pairs must join `original` with `reverse`. Event Order pairs
   must join `order_1` with `order_2`, comparing opposite sequential orders.
   Simultaneous variants (`order_0`) and single-video Event Order questions are
   outside this rule's candidate pool.
4. A pair must have the same question text and the same multiset of choice
   texts, but different correct answer texts. Comparison collapses whitespace
   and applies Unicode `casefold()`. Choice letters/order are ignored only for
   matching; exported choices remain unchanged. A shared question index alone
   is not sufficient to establish a pair.
5. Keep one pair per group: choose the smallest tuple of
   `(left.question_index, right.question_index, left.question_id, right.question_id)`.
   Here left/right follow the variant order in rule 3.
6. For each dimension, rank eligible groups by the ascending hexadecimal SHA-256
   digest of the UTF-8 string
   `tempcompass-pilot40-v1:<dimension>:<source_group_id>`.
   Break a digest tie by lexicographic `source_group_id` and take the first ten
   groups. This does not depend on JSON iteration order or random generator state.
7. Export both questions from every selected pair, left before right. Export
   Attribute Change first, then Event Order. Fail if either dimension has fewer
   than ten eligible groups; never fill a quota by splitting pairs.

There are 48 eligible Attribute Change groups and 19 eligible Event Order groups
in the pinned release. All selected questions have original question index 0.
The selected Attribute Change questions include 12 size/shape, 4 color/light,
2 combined, and 2 other change questions; these subtype counts are an outcome
of the fixed ranking, not additional selection quotas.

## Generate and inspect

Run from the repository root:

```bash
.venv/bin/python -m src.data.select_tempcompass
```

On Windows use `.venv\Scripts\python.exe`. `--root PATH` changes the input
dataset root; `--out PATH` changes the output directory. Local videos must
exist and be nonempty, as required by the dataset reader. Preparation with
`--check-videos` provides full decoding validation separately.

Default outputs under ignored `data/tempcompass/subsets/pilot40_v1/`:

| File | Contents |
| --- | --- |
| `questions.jsonl` | All 40 complete rows, with `selection_pair_id` and reciprocal `paired_question_id` |
| `questions.csv` | Reviewable table of all 40 questions, options A-D, correct answers, videos, and pair links |
| `manifest.json` | Exact selection rules, input annotation SHA-256 hashes, ordered question IDs, and all 20 pairs |

Every `video_path` remains relative to `data/tempcompass/`, not to the subset
directory. Videos are referenced in place rather than copied. `source_group_id`
identifies a processing group; different groups/dimensions can reuse source
videos, so the 20 selected pairs are not necessarily 20 independent statistical
clusters.

## Validation

`python -m pytest -q` passes 28 repository tests. Selection tests check shuffled
input stability, complete reciprocal pair membership, fixed question ordering,
different answer content, matching question/options, and failure when there are
too few eligible pairs.

The generated subset was checked for 40 unique question IDs, a 20/20 dimension
split, 20 complete pairs, 40 existing video paths, and opposite `event1`/`event2`
metadata for every selected Event Order pair. Regenerating into a second
directory produced byte-identical JSONL, CSV, and manifest files.
