"""Choose the GPU precision before importing Transformers or installing bitsandbytes."""

import torch


def resolve_precision(mode: str, requested: str) -> str | None:
    if mode not in {"tokens", "pilot", "main", "full"}:
        raise ValueError("Choose mode tokens, pilot, main or full")
    if mode == "tokens":
        return None
    if requested not in {"auto", "bf16", "nf4"}:
        raise ValueError("Choose auto, bf16 or nf4")
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a CUDA GPU or select MODE = 'tokens'.")
    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    native = torch.cuda.is_bf16_supported(including_emulation=False)
    if requested == "auto":
        # Leave room for activations and generation above the BF16 weight footprint.
        if native and gpu.total_memory >= 20 * 1024**3:
            return "bf16"
        if mode == "pilot":
            return "nf4"
        raise RuntimeError(
            f"{gpu.name}: choose a BF16 GPU with enough memory for {mode}, or explicitly "
            "set PRECISION = 'nf4' for a separate quantized experiment."
        )
    if requested == "bf16" and not native:
        raise RuntimeError(f"{gpu.name} lacks native BF16. Use PRECISION = 'nf4' or switch GPU.")
    return requested
