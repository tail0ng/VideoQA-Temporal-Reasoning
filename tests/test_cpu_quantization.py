"""The optional CPU kernel must preserve actual native quantized weight bytes."""
import pytest

torch = pytest.importorskip('torch')
bnb = pytest.importorskip('bitsandbytes')

from src.inference.cpu_quantization import install_bounded_cpu_quantizer


def test_bounded_cpu_quantization_is_bit_exact_to_native_kernel():
    torch.set_num_threads(4)
    generator = torch.Generator().manual_seed(731)
    cases = []
    # Every matrix crosses multiple production chunk boundaries. Include zero
    # blocks and a non-contiguous matrix, both relevant to weight handling.
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        weights = torch.randn(512, 2048, generator=generator).to(dtype)
        weights[:2] = 0
        for blocksize in (64, 128):
            for nested in (False, True):
                source = weights.t() if blocksize == 128 else weights
                packed, state = bnb.functional.quantize_4bit(
                    source, blocksize=blocksize, compress_statistics=nested, quant_type='nf4')
                cases.append((source, blocksize, nested, packed, state))
    install_bounded_cpu_quantizer()
    for source, blocksize, nested, expected_bytes, expected_state in cases:
        actual_bytes, state = bnb.functional.quantize_4bit(
            source, blocksize=blocksize, compress_statistics=nested, quant_type='nf4')
        assert torch.equal(actual_bytes, expected_bytes)
        assert torch.equal(state.absmax, expected_state.absmax)
        assert torch.equal(state.code, expected_state.code)
        assert state.shape == expected_state.shape and state.dtype == expected_state.dtype
        assert state.blocksize == expected_state.blocksize and state.quant_type == 'nf4'
        if nested:
            assert torch.equal(state.offset, expected_state.offset)
            assert torch.equal(state.state2.absmax, expected_state.state2.absmax)
            assert torch.equal(state.state2.code, expected_state.state2.code)
