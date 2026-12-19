# VideoQA-Temporal-Reasoning
Experimental evaluation of visual token allocation for temporal reasoning in VideoQA.

## Environment setup

Use Python 3.11 for development. Keep each environment local to this repository
in `.venv`; do not install project packages globally. The pinned dependencies
are shared across Windows and Linux. CUDA is optional for preprocessing and
other local development.

### Windows (PowerShell)

Install Python 3.11, then from the repository root run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

In VS Code, open this repository and select `.venv\Scripts\python.exe` as the
Python interpreter. The workspace settings select it automatically.

### Linux (bash)

Install Python 3.11 and its `venv` support, then from the repository root run:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

In VS Code, select `.venv/bin/python` as the Python interpreter.

### Optional CUDA-enabled PyTorch for GPU inference

The standard requirements install is sufficient for preprocessing and CPU
development; a CUDA-capable GPU is not required. For an NVIDIA GPU, first
install the requirements above, then replace PyTorch with the matching
CUDA-enabled build. For example, CUDA 12.8 wheels for PyTorch 2.7.1:

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
```

**Linux (bash):**

```bash
.venv/bin/python -m pip install --force-reinstall --no-deps torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
```

Choose a PyTorch wheel compatible with the target machine's NVIDIA driver using
the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).
Check GPU availability with:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

On Windows, use `.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"`.
This project setup does not download model weights or datasets.

## VideoQA preprocessing (WBS 6.1–6.4)

Input: one local video readable by OpenCV (for example `data\sample.mp4`); no
TempCompass question file or model is required. The CLI requires `--video` and
`--out`. Sampling is fixed at 12 equal-duration interval midpoints. Videos with
fewer than 12 frames, unreadable/empty files, or invalid video metadata fail
with an error. Codec support depends on the local OpenCV build.

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m src.preprocessing.run --video data\sample.mp4 --out outputs\sample
```

The output contains exactly 12 full-frame PNGs and 48 crop PNGs, plus the JSON
manifest:

```text
outputs/sample/
|-- manifest.json
|-- frames/frame_00.png ... frame_11.png
|-- crops/frame_00_top_left.png ... frame_11_bottom_right.png
```

`A` is an ordered JSON list of 12 full-frame entries. `B` is an ordered list of
60 entries grouped per sample as `full`, `top_left`, `top_right`, `bottom_left`,
`bottom_right`. Each entry has integer `sample_index`, numeric
`target_timestamp_s`, nullable numeric `reported_timestamp_s` and
`decoded_frame_index`, string `role`, and relative string `image_path`.
Example entry:

```json
{"sample_index":0,"target_timestamp_s":0.166667,"reported_timestamp_s":0.166667,"decoded_frame_index":2,"role":"top_left","image_path":"crops/frame_00_top_left.png"}
```

Khoa can select `A` or `B`, resolve image paths relative to `manifest.json`,
and preserve entry order and time/role labels when creating inference messages.
`target_timestamp_s` is the planned midpoint; `reported_timestamp_s` is the
decoder's reported time and can be null or approximate:

```python
import json
from pathlib import Path
from PIL import Image

manifest_path = Path("outputs/sample/manifest.json")
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
image_root = manifest_path.parent
configuration = "B"  # or "A"
for entry in manifest[configuration]:
    with Image.open(image_root / entry["image_path"]) as image:
        item = {
            "image": image.convert("RGB"),
            "target_time_seconds": entry["target_timestamp_s"],
            "reported_time_seconds": entry["reported_timestamp_s"],
            "role": entry["role"],
            "sample_index": entry["sample_index"],
        }
        # Pass item to the inference message/processor here.
```

OpenCV timestamps are approximate for some codecs and VFR videos. The inference
manifest loader (`src/inference/inputs.py`) uses `reported_timestamp_s` when
available, falls back to `target_timestamp_s`, and rejects duplicate decoded
indices, non-increasing timestamps, and inconsistent crop metadata.

## Qwen2.5-VL GPU inference and reproducibility (WBS 5.7–5.9, 6.5–6.10, 8.1)

The canonical configuration for the verified 40-question TempCompass BF16 run
(`main_bf16_pilot40_v1_colab`) is stored in
[`configs/gpu_bf16_pilot40_v1.json`](configs/gpu_bf16_pilot40_v1.json):

- **Model & revision:** `Qwen/Qwen2.5-VL-7B-Instruct` at commit
  `cc594898137f460bfe9f0759e9844b3ce807cfb5`
- **Precision & decoding:** `torch.bfloat16` (native BF16 GPU ≥ 20 GiB VRAM),
  `sdpa` attention, `batch_size=1`, greedy decoding (`do_sample=False`,
  `max_new_tokens=8`, `num_beams=1`)
- **Visual-token budget:** `full=112` (`392×224`, 1,344 visual tokens in A),
  `crop=28` (`196×112`, 2,688 visual tokens in B), and C′ matched within 5%
  without upscaling above source pixels (`560×308`, 2,640 visual tokens,
  1.79% relative gap, 40/40 matched)

### Run from CLI (local GPU or CPU token preflight)

First prepare the fixed 40-question subset (see
[`docs/tempcompass-pilot40.md`](docs/tempcompass-pilot40.md)):

```bash
.venv/bin/python -m src.data.select_tempcompass
```

Verify actual processor visual-token counts and B–C′ matching on CPU before
allocating a GPU:

```bash
.venv/bin/python -m src.inference.run \
  --config configs/gpu_bf16_pilot40_v1.json \
  --mode tokens \
  --out outputs/tokens_pilot40_v1
```

Run the full BF16 GPU experiment (includes the 1-image warm-up and smoke check
saved to `smoke.json`, followed by all 120 A/B/C′ runs with resumable JSONL/CSV
logging):

```bash
.venv/bin/python -m src.inference.run \
  --config configs/gpu_bf16_pilot40_v1.json \
  --mode main \
  --precision bf16 \
  --out outputs/main_bf16_pilot40_v1
```

### Run on Colab or Kaggle (with Google Drive checkpointing)

Run `python notebooks/pack.py` from the repository root to package `src/` into
`outputs/khoa_colab_kaggle.ipynb` and upload it to Colab or Kaggle. For a local
kernel with the repository available, open
[`notebooks/khoa_inference.ipynb`](notebooks/khoa_inference.ipynb).

- **Google Drive checkpointing & auto-resume:** The notebook mounts Google Drive
  automatically on Colab, caches the SHA-256-verified TempCompass archive
  (`tempcompass_videos.zip`, 418 MB) once on Drive while keeping decoded frames
  and PNG manifests on fast local SSD, appends every inference row in O(1) to
  `predictions.jsonl` with `fsync`, and atomically mirrors lightweight checkpoints
  (`run_config.json`, `smoke.json`, `predictions.jsonl`, `predictions.csv`,
  `resource_usage.csv`, `checkpoint_status.json`, and `eval/`) to Drive every
  `SYNC_EVERY` rows and inside `finally:`. Re-running with the same `RUN_ID` on
  a fresh Colab VM restores from Drive and resumes automatically even if the
  host GPU driver changed.
- Default `PRECISION = "auto"` selects BF16 on GPUs with native BF16 and
  ≥ 20 GiB VRAM, and NF4 (FP16 compute, vision encoder and LM head kept in
  FP16) on Tesla T4 pilots. `main` and `full` runs require an explicit `"nf4"`
  flag on smaller GPUs; keep quantized runs separate from BF16.
- `CONFIGS` accepts any ordered subset of `("A", "B", "C_prime", "T", "S")`,
  supporting both the core A/B/C′ token-allocation comparison and the text-only
  (`T`) and single-middle-frame (`S`) diagnostic baselines.
- `read_questions()` accepts flat JSON/CSV exports, `pilot40_v1/questions.jsonl`,
  and the full 1,580-question `processed/multi-choice.jsonl` export. Ground
  truth is never included in model prompts.

| Mode | Inputs | Output |
| --- | --- | --- |
| `tokens` | CPU + Qwen processor | Image counts, 28-px grids, actual visual/text tokens, B–C′ match flags |
| `pilot` | GPU + pilot sample | One-image warm-up & smoke check (`smoke.json`), selected configs |
| `main` | GPU + 40-question split | 40 questions × selected configs with resumable JSONL/CSV + auto-scoring |
| `full` | GPU + full TempCompass (1,580 questions, 5 dims) | Resumable checkpointed run + Drive backup + `summary.csv` (median/p95) & exact McNemar `paired_comparisons.csv` |

### Output schema, scoring, and verified artifacts

Each run directory writes `run_config.json`, `smoke.json`, `predictions.jsonl`,
`predictions.csv`, and `resource_usage.csv` (joined by `run_id`, `question_id`,
and `config`). `preprocess_ms` covers PNG loading through processor output,
`inference_ms` covers CUDA-synchronized `model.generate`, `total_ms` includes
transfer and decoding, and `peak_vram_mib` records `torch.cuda.max_memory_allocated`
including model weights.

Verified lightweight outputs are archived for both the full 1,580-question,
5-configuration A100 40GB BF16 benchmark (`full_bf16_tempcompass_full_v1`) in
[`experimental_result_sheets/gpu_bf16_tempcompass_full_v1/`](experimental_result_sheets/gpu_bf16_tempcompass_full_v1/README.md)
(config: [`configs/gpu_bf16_tempcompass_full_v1.json`](configs/gpu_bf16_tempcompass_full_v1.json);
7,900 verified runs, 100% B–C′ token match, exact McNemar paired tests, and
338-pair contrast analysis) and the earlier 40-question subset
(`main_bf16_pilot40_v1_colab`, reproduced 120/120 bit-for-bit) in
[`experimental_result_sheets/gpu_bf16_pilot40_v1/`](experimental_result_sheets/gpu_bf16_pilot40_v1/README.md).

To re-score any configuration CSV against the reference subset:

```bash
.venv/bin/python -m src.evaluation.evaluate \
  --predictions outputs/main_bf16_pilot40_v1/predictions_A.csv \
  --questions data/tempcompass/subsets/pilot40_v1/questions.jsonl
```

Run all repository tests with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Keep input videos in ignored `data/`. Verified research outputs belong under
`outputs/` and are tracked by Git; see [the output guide](outputs/README.md)
for the source, structure, and contribution workflow. Do not commit source
videos or generated images unless they are explicitly reviewed and approved.
