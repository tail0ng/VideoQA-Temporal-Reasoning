# Research outputs

This directory stores verified, shareable experiment artifacts. It is not a
dumping ground for local generated files: contributors should add only data
that has been reviewed, contains no credentials or personal information, and
has a clear source and run ID.

## Current artifact

`pilot40_v1/` contains the unique metadata from Khoa's
`main_bf16_pilot40_v1_colab` pilot run:

- `SOURCE.txt` identifies the TempCompass source and selected subset.
- `LICENSE` records the source dataset license.
- `questions.jsonl` contains 40 selected questions and their answer metadata.
- `inventory.jsonl` records 40 source video variants, dimensions, frame counts,
  durations, byte sizes, and SHA-256 hashes.
- `token_check.csv` records the visual-token checks for the 120 question/configuration
  combinations.
- `token_config.json` records the model revision, token budget, generation
  settings, and run phase.

The evaluation files (`by_question.csv`, `paired_comparisons.csv`,
`scores_*.json`, and `summary.csv`) are not duplicated here. Their verified
copies live in `experimental_result_sheets/gpu_bf16_pilot40_v1/`, and the
source bundle's versions match those files after normalizing CRLF/LF line
endings.

## Reading the files

- Read `questions.jsonl` and `inventory.jsonl` one JSON object per line.
- Use `token_check.csv` to inspect per-question visual-token accounting.
- Use `token_config.json` for model, revision, token-budget, and decoding
  metadata.
- Use `experimental_result_sheets/gpu_bf16_pilot40_v1/` for scored predictions,
  summaries, paired comparisons, and run configuration.

The source bundle also contained a 44 MB `pilot40_v1_kaggle.zip` with source
videos and two notebook archives. The video archive is omitted because source
videos are not required for result verification and are protected by the
repository's dataset-video policy. Notebook and evaluation archives are also
omitted because the repository already tracks the reviewed notebook/source
files and the evaluation outputs in their canonical locations.

## Adding future outputs

1. Place artifacts under `outputs/<run_id>/`.
2. Use a run ID that identifies the model, precision, dataset, and version.
3. Add a `README.md` or manifest describing source, configuration, model
   revision, hardware, precision, and file meanings.
4. Preserve raw predictions and measurements; do not rewrite them to fit a
   conclusion.
5. Check file sizes and sharing rights before committing. Never commit secrets,
   credentials, model weights, checkpoints, caches, temporary files, source
   videos, or personal data.
6. Use `git check-ignore -v` to verify that a reviewed artifact is not ignored.
