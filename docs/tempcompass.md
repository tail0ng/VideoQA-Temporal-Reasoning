# TempCompass data preparation

## Scope from the proposal

The experiment uses the multiple-choice task only: 1,580 questions across
410 processed video variants and five temporal dimensions. Preserve original
video IDs, source/variant relationships, option order, and ground-truth answers.
The expected question counts are action 338, speed 317, direction 335,
attribute_change 288, and order 302 (proposal, section 7.2.2).

## Implementation plan

- Download the released questions and metadata from the official
  [TempCompass repository](https://github.com/llyx97/TempCompass).
- Download processed videos from the
  [Hugging Face mirror linked by the authors](https://huggingface.co/datasets/lmms-eval/TempCompass).
- Keep raw annotations, video files, and normalized JSONL under ignored
  `data/tempcompass/`; commit scripts and instructions only.
- Provide a reusable reader and command-line export for video ID, question,
  ordered choices, and answer, retaining dimension and source information.
- Validate annotations and video coverage, run repository tests, and check a
  real video with the existing preprocessing pipeline.

This step prepares the dataset; it does not select experimental subsets or
define conflicting question pairs for evaluation.
