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

The inference reader resolves image paths relative to `manifest.json` and
preserves entry order and time/role labels when creating inference messages.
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

OpenCV timestamps are approximate for some codecs and VFR videos. The reader
uses decoder time when available, falls back to the target time, and rejects
duplicate decoded indices, non-increasing times and inconsistent crop metadata.

## Qwen inference on Colab or Kaggle (WBS 5.7–5.9, 6.5–6.10)

Run `python notebooks/pack.py` from the checkout and upload
`outputs/khoa_colab_kaggle.ipynb` to Colab or Kaggle. It includes the Python
source from this checkout. Regenerate it after editing the modules. For a
local kernel with the repo available, open [the source notebook](notebooks/khoa_inference.ipynb).
Use a fresh session with internet access. The hosted setup installs the pinned
Hugging Face packages into a session directory and uses the runtime's CUDA
PyTorch. The default pilot (`PRECISION = "auto"`) uses BF16 on GPUs with native
support and at least 20 GiB of VRAM. On a Tesla T4 it selects NF4 with FP16
compute, retaining the vision encoder and LM head in FP16. This threshold is
a pilot heuristic. Main runs require an explicit `"nf4"` selection on smaller
GPUs. Keep quantized results separate from BF16. Both use batch size 1, SDPA
and greedy decoding with up to 8 new tokens.

| MODE | Inputs | Output |
| --- | --- | --- |
| `tokens` | CPU and Qwen processor | Image counts, grids, actual token counts and match flags |
| `pilot` | GPU, built-in examples or a pilot sample file | One-image warm-up and smoke test, A/B/C′ runs |
| `main` | GPU and the team's 40-question sample | 120 rows including unsuccessful attempts |

Set `SAMPLES` to an array of objects in JSON, a JSONL file, or a CSV with
the same fields. Keep video IDs as strings. The reader also accepts
`Question ID`-style headers, labeled options on separate lines inside
`question`, and `order` for Event Order. Ground truth stays out of the prompt.

```json
{"question_id":"pilot-attr","video_id":"1059718130","category":"attribute_change","question":"What is happening to the video's brightness?","options":{"A":"getting darker","B":"staying the same","C":"turning brighter"}}
```

Use `VIDEO_DIR/<video_id>.mp4`, an optional per-row `video_path`, or existing
`MANIFEST_DIR/<video_id>/manifest.json` with its PNGs. Existing manifests take
priority. Use a writable manifest directory to generate missing entries.
Keep pilot source videos and variants separate from the 20 Attribute Change
and 20 Event Order questions. Preserve `pair_id` when available.

The initial pilot caps are 112 visual tokens per full image and 28 per crop.
Each image is resized once from the original, then processed with further
resizing and truncation disabled. C′ searches 28-pixel grids above A within
source dimensions, allowing rounding of a common scale. The actual count of
image positions is cross-checked against the merged grids. Use C′ rows with
`token_match=True` (relative gap at most 5%) for the matched comparison.
Larger gaps are logged for diagnostics. `unmatched` means no larger grid fit.

The final cell exports a ZIP. Join `predictions.csv` and `resource_usage.csv`
by `run_id`, `question_id` and `config` (`A`, `B`, `C_prime`). Keep
`invalid_answer` for scoring. `preprocess_ms` covers loading PNGs through
processor output, `inference_ms` covers synchronized generation, and
`total_ms` includes device transfer and decoding. Video extraction and model
loading are separate. `peak_vram_mib` measures peak PyTorch GPU allocation
including model weights. Save `smoke.json` and `run_config.json` alongside the CSVs.

Use one writer per output directory. Each attempt updates `predictions.jsonl`
and refreshes the CSVs. Restore the run directory on persistent storage to
resume. The same settings retry `oom` and `error` rows, skipping completed rows.
Use a fresh `RUN_ID` when changing inputs, precision, code or token caps.

Run all repository tests with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Keep input videos in ignored `data/` and generated results in ignored `outputs/`;
do not commit videos or generated images.
