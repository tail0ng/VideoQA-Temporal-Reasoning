"""Bound CPU NF4 temporary memory while reusing bitsandbytes' native kernel.

bitsandbytes 0.48.2's default quantizer expands each input element against the
16-entry codebook. Dispatch block-aligned slices through that SAME default
kernel, then concatenate packed bytes and block scales before the library's
unchanged, global double-quantization step. No model/precision change.
"""
from __future__ import annotations

_installed = False


def install_bounded_cpu_quantizer(max_elements=262144):
    global _installed
    if _installed:
        return
    import bitsandbytes  # Register the original operators before CPU override.
    import torch

    if max_elements < 4096:
        raise ValueError('max_elements must be >=4096')
    original = torch.ops.bitsandbytes.quantize_4bit.default
    default_dispatch = torch._C.DispatchKeySet(torch._C.DispatchKey.CompositeExplicitAutograd)

    @torch.library.register_kernel('bitsandbytes::quantize_4bit', 'cpu')
    def quantize_in_blocks(values, blocksize, quant_type, quant_storage):
        chunk = max(blocksize, (max_elements // blocksize) * blocksize)
        if values.numel() <= chunk:
            return original.redispatch(default_dispatch, values, blocksize, quant_type, quant_storage)
        flattened = values.reshape(-1)
        packed, scales = [], []
        for start in range(0, flattened.numel(), chunk):
            part, absmax = original.redispatch(
                default_dispatch, flattened[start:start+chunk], blocksize, quant_type, quant_storage)
            packed.append(part)
            scales.append(absmax)
        return torch.cat(packed, dim=0), torch.cat(scales, dim=0)

    _installed = True
