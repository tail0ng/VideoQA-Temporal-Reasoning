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

## TempCompass data (multiple-choice)

Run from the repository root with the local Python environment. On Windows,
replace `.venv/bin/python` with `.venv\Scripts\python.exe`:

```bash
.venv/bin/python -m src.data.prepare_tempcompass --check-videos
.venv/bin/python -m src.data.tempcompass --limit 1
```

Preparation downloads the original annotations and 410 released videos, checks
SHA-256 hashes, and exports all 1,580 multiple-choice questions to
`data/tempcompass/processed/multi-choice.jsonl`. `--check-videos` additionally
decodes every frame and writes a video inventory. All downloaded/generated data
stays under the ignored `data/` directory.

The reader provides video ID, question, ordered choices, ground-truth label/text,
and source/variant metadata. See [the data guide](docs/tempcompass.md) for the
schema, filtering/export commands, offline use, and Python API.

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

This is the proposed handoff contract; `src/inference/` currently has no
implementation to integrate with. Do not treat image count as a fixed visual
token count. OpenCV timestamps are approximate for some codecs and VFR videos;
verify them using a real TempCompass sample before experimental use.

Run all repository tests with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Keep input videos in ignored `data/` and generated results in ignored `outputs/`;
do not commit videos or generated images.
