# Reproducibility guide

This guide describes the verified full-benchmark profile. It does not require
rerunning 7,900 model calls.

## Verified environment

- Python: 3.13.18 in the recorded A100 run; repository development uses
  Python 3.11.
- Model: `Qwen/Qwen2.5-VL-7B-Instruct`.
- Model revision: `cc594898137f460bfe9f0759e9844b3ce807cfb5`.
- Hardware: NVIDIA A100-SXM4-40GB, 40,441.375 MiB VRAM, driver 580.82.07.
- Precision: native `torch.bfloat16`; attention: `sdpa`.
- Stack: PyTorch `2.14.1+cu130`, CUDA 13.0, Transformers 4.52.4.
- Decoding: `do_sample=false`, `num_beams=1`, `max_new_tokens=8`.
- Batch size: 1.
- Run ID: `full_bf16_tempcompass_full_v1`.
- Dataset scope: 1,580 questions, 410 video variants, 5 temporal aspects.
- Samples SHA-256:
  `9493789b66a87d94a4a6f7077a996866f207598c0598176f5bbe1a6da500122e`.

## Local setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The repository requirements pin the Python packages used for preprocessing,
evaluation, and tests. CUDA-enabled PyTorch is optional for CPU/preprocessing
work and must match the target NVIDIA driver.

## Dataset and preprocessing

The full run consumes:

- Questions:
  `data/tempcompass/processed/multi-choice.jsonl`
- Videos:
  `data/tempcompass/videos/`
- Preprocessing manifests:
  `outputs/tempcompass/`

The 12-frame sampling rule uses equal-duration interval midpoints. The
preprocessing CLI is:

```powershell
.\.venv\Scripts\python.exe -m src.preprocessing.run --video data\sample.mp4 --out outputs\sample
```

## Full-run configuration

Use `configs/gpu_bf16_tempcompass_full_v1.json`. The verified artifact
directory is:

`experimental_result_sheets/gpu_bf16_tempcompass_full_v1/`

The run contains 7,900 rows across A, B, C_prime, T, and S. Do not rerun
inference to verify the checked-in paper values; use the lightweight audit:

```powershell
.\.venv\Scripts\python.exe scripts\verify_paper_results.py
```

The verifier checks:

- 1,580 unique question IDs.
- 7,900 prediction and resource rows.
- 100% checkpoint completion.
- Per-config correctness and summary accuracy.
- One invalid text-only answer.
- 100% C_prime token matching.
- Exact McNemar comparison values.
- 338 contrast-pair totals.

## Result paths

- Raw predictions:
  `experimental_result_sheets/gpu_bf16_tempcompass_full_v1/run/predictions.csv`
- Resource measurements:
  `experimental_result_sheets/gpu_bf16_tempcompass_full_v1/run/resource_usage.csv`
- Per-question joins:
  `experimental_result_sheets/gpu_bf16_tempcompass_full_v1/by_question.csv`
- Summary:
  `experimental_result_sheets/gpu_bf16_tempcompass_full_v1/summary.csv`
- Paired tests:
  `experimental_result_sheets/gpu_bf16_tempcompass_full_v1/paired_comparisons.csv`
- Contrast pairs:
  `experimental_result_sheets/gpu_bf16_tempcompass_full_v1/contrast_pairs_summary.csv`

## Paper build

```powershell
Set-Location paper
latexmk -pdf main.tex
```

The final manuscript is `paper/main.pdf`. The build uses repository-relative
paths and includes the four reviewed PNG figures.
