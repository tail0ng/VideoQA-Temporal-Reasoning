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
