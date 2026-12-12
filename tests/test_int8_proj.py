"""quantize_int8_convrot_proj / int8_mm_quantized against int8_linear and F.linear."""

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

import comfy_kitchen as ck
from comfy_kitchen.backends.eager.quantization import quantize_int8_convrot_weight

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(("m", "k", "r"), [(1, 256, 8), (333, 1024, 16), (512, 3072, 96), (64, 8192, 32), (40, 512, 192)])
def test_quantizer_matches_int8_linear_and_projection_matches_linear(dtype, m, k, r):
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda")
    x[:, torch.randperm(k)[:8]] *= 30
    x = x.to(dtype)
    proj = torch.randn(r, k, device="cuda") * k**-0.5
    weight, weight_scale = quantize_int8_convrot_weight(torch.randn(320, k, device="cuda"), 256)

    q, s, h = ck.quantize_int8_convrot_proj(x, proj)
    q_ref, s_ref = ck.quantize_int8_convrot_proj(x)[:2]
    assert torch.equal(q, q_ref) and torch.equal(s, s_ref)
    assert _rel(h, F.linear(x.bfloat16(), proj.bfloat16())) < 1e-2

    y = ck.int8_mm_quantized(q, s, weight, weight_scale, out_dtype=torch.bfloat16)
    y_ref = ck.int8_linear(
        x, weight, weight_scale, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256
    )
    # a code here and there lands on the other side of a rounding tie
    assert _rel(y, y_ref) < 1e-3


def test_without_projection_and_empty_rows():
    x = torch.randn(0, 512, device="cuda", dtype=torch.bfloat16)
    q, s, h = ck.quantize_int8_convrot_proj(x, torch.randn(4, 512, device="cuda"))
    assert q.shape == (0, 512) and s.shape == (0, 1) and h.shape == (0, 4)
    _, _, h = ck.quantize_int8_convrot_proj(torch.randn(4, 512, device="cuda"))
    assert h is None


@pytest.mark.parametrize("k", [3072, 8192, 9216, 16384])
def test_standalone_quantizer_fast_rows_feed_the_gemm(k):
    """The standalone ConvRot quantizer on bf16 rows of 3072 to 16384 columns (the fast
    kernel where the build has it), then int8_mm_quantized, against int8_linear."""
    from comfy_kitchen.backends import cuda as ckc

    torch.manual_seed(0)
    x = torch.randn(333, k, device="cuda")
    x[:, torch.randperm(k)[:8]] *= 30
    x = x.bfloat16()
    weight, weight_scale = quantize_int8_convrot_weight(torch.randn(320, k, device="cuda"), 256)
    q, s = ckc.quantize_int8_rowwise_convrot(x, 256)
    y = ck.int8_mm_quantized(q, s, weight, weight_scale, out_dtype=torch.bfloat16)
    y_ref = ck.int8_linear(
        x, weight, weight_scale, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256
    )
    # the fast kernel's bf16 rounding of the row, scale and quotient
    assert _rel(y, y_ref) < 2e-2
