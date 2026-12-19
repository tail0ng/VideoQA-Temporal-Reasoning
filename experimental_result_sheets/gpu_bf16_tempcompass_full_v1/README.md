# Verified Full TempCompass GPU BF16 Run (`full_bf16_tempcompass_full_v1`)

Lightweight raw logs and evaluation sheets for the complete **1,580-question, 5-dimension TempCompass multiple-choice benchmark** across all **5 configurations** (`A`, `B`, `C_prime`, `T`, `S` = **7,900 verified inferences**), executed on Google Colab (`NVIDIA A100-SXM4-40GB`, native `torch.bfloat16`, `sdpa`, `batch_size=1`, greedy decoding) with resumable Google Drive checkpointing across two sessions.

## Files

- `run/run_config.json`: Frozen model revision (`cc594898137f460bfe9f0759e9844b3ce807cfb5`), software stack (`transformers 4.52.4`, `torch 2.14.1+cu130`, CUDA `13.0`), `samples_sha256`, and both resumable session entries.
- `run/smoke.json`: Model load time (`54.62 s`), loaded VRAM (`15,816.1 MiB`), and single-image warm-up/smoke verification (`195.95 ms`, `15,882.6 MiB`).
- `run/checkpoint_status.json`: Final completion ledger (`7,900/7,900` finished rows, `100.0%` complete).
- `run/predictions.csv`: All 7,900 per-question predictions and raw outputs.
- `run/resource_usage.csv`: All 7,900 per-question image grids, visual/text token counts, B–C′ matching gaps, synchronized latency measurements, and peak VRAM logs.
- `by_question.csv`: Wide per-question table joining all 5 configurations with ground-truth labels and scoring flags (1,580 rows).
- `summary.csv`: Accuracy, validity, mean visual/text tokens, token-match rate, median & p95 latency, and peak VRAM overall and per temporal dimension.
- `paired_comparisons.csv`: Exact two-sided McNemar paired tests across all eligible matched questions (`n = 1,580`, 100.0% token-matched).
- `contrast_pairs_summary.csv`: Full-benchmark contrast-pair both-correct accuracy and same-answer collapse analysis across all 338 compatible contrast pairs (`141` Attribute Change `original/reverse`, `141` Direction `original/reverse`, `56` Event Order `order_1/order_2`).

## Key Verification Checks

- **Completeness & Validity:** `7,900/7,900` rows completed; `1,580/1,580` `ok` in `A`, `B`, `C_prime`, `S`; `1,579/1,580` `ok` + `1` `invalid_answer` in `T` (`1024867412_1034049020_0:order:2`, where an upstream missing newline yielded two parsed choices and `T` output `C`).
- **Visual-Token Matching (B vs. C′):** `1,580/1,580` (**100.0%**) within `≤ 5%` without upscaling:
  - 1,361 landscape questions: `A = 392×224` (`1,344` tok), `B = 392×224 + 4×196×112` (`2,688` tok), `C′ = 560×308` (`2,640` tok, `1.79%` gap).
  - 219 portrait/square questions: `A = 280×308` (`1,320` tok), `B = 280×308 + 4×140×140` (`2,520` tok), `C′ = 392×420` (`2,520` tok, `0.00%` exact match).
- **Exact Reproducibility Against Pilot40:** On the 40 questions belonging to `pilot40_v1`, predictions match `experimental_result_sheets/gpu_bf16_pilot40_v1` **120/120 (100.0% bit-for-bit)** across `A`, `B`, and `C_prime` (`82.5% / 85.0% / 85.0%`), while the new diagnostic baselines on those 40 questions score `T = 40.0%` (`3/20` pairs) and `S = 32.5%` (`0/20` pairs).
