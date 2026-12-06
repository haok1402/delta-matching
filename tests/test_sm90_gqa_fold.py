"""Bitwise checks for the D256 SM90 in-kernel GQA backward."""
import pytest
import torch

from delta_matching.attn import _ops_gt
from delta_matching.core import _matched_delta_inkernel, blocks
from delta_matching.producers import doq_m17, quant_qkv_m17


def backward_operands(batch, ratio, causal, *, cancellation=False):
    n, d, hkv = 4096, 256, 2
    hq = ratio * hkv
    opts = dict(device="cuda", dtype=torch.bfloat16)
    generator = torch.Generator(device="cuda").manual_seed(1)

    def random_input(*shape):
        return torch.randn(shape, generator=generator, **opts)

    q, k, v = (random_input(batch, h, n, d) for h in (hq, hkv, hkv))
    if cancellation:
        # Equal attention within a KV group gives dV proportional to these
        # exact powers of two. Serial addition loses a different term.
        q = q[:, ::ratio].repeat_interleave(ratio, dim=1)
        weights = [2**26, 1, -(2**26), 0, 1] + [0] * (ratio - 5)
        grad = torch.tensor(weights * hkv, **opts).view(1, 1, hq, 1).expand(batch, n, hq, d).contiguous()
    else:
        grad = random_input(batch, n, hq, d)
    q8, qs, k8, ks, v8, vs, kt, qt = quant_qkv_m17(q, k, v, want_qt=True, blocks=blocks(d))

    def bshd(x, h):
        return x.view(batch, h, n, d).transpose(1, 2)

    q8s, k8s, v8s = (x.view(batch, h, -1) for x, h in ((qs, hq), (ks, hkv), (vs, hkv)))
    ops = _ops_gt()
    o, lse = ops.fwd_fp8(bshd(q8, hq), bshd(k8, hkv), bshd(v8, hkv), q8s, k8s, v8s, d**-0.5, causal)
    do8, dos, delta, dot = doq_m17(grad, o, hq, blocks(d)[0], want_delta=not causal, want_twin=True)
    if causal:
        delta = _matched_delta_inkernel(q8, qs, k8, ks, v8, vs, do8, dos, kt,
                                        lse.view(batch * hq, n), hq, n, d, True, Hk=hkv)
    return (bshd(do8, hq), bshd(q8, hq), bshd(k8, hkv), bshd(v8, hkv),
            lse, delta.view(batch, hq, n), kt.view(batch, hkv, d, n),
            qt.view(batch, hq, d, n), dot.view(batch, hq, d, n),
            q8s, k8s, v8s, dos.view(batch, hq, -1), d**-0.5, causal)


def fold_reference(tensor, ratio):
    b, n, h, d = tensor.shape
    return tensor.permute(0, 2, 1, 3).reshape(b, h // ratio, ratio, n, d).sum(2)


def check_backward(batch, ratio, causal, operands):
    ops = _ops_gt()
    ref_q, ref_k, ref_v = ops.bwd_fp8_t(*operands)
    dq, dk, dv = ops.bwd_fp8_t_gqa(*operands)
    assert dk.shape == dv.shape == (batch, 2, 4096, 256)
    assert dk.is_contiguous() and dv.is_contiguous()
    for name, got, expected in (
        ("dQ", dq, ref_q),
        ("dK", dk, fold_reference(ref_k, ratio)),
        ("dV", dv, fold_reference(ref_v, ratio)),
    ):
        got_bits = got.view(torch.int16)
        expected_bits = expected.view(torch.int16)
        if not torch.equal(got_bits, expected_bits):
            mismatches = (got_bits != expected_bits).count_nonzero().item()
            raise AssertionError(f"{name}: {mismatches}/{got.numel()} mismatches at B={batch}, G={ratio}, causal={causal}")


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
                    reason="requires SM90 with 16-CTA clusters")
@pytest.mark.parametrize("causal", (True, False))
@pytest.mark.parametrize("ratio", (8, 16))
@pytest.mark.parametrize("batch", (1, 2, 4))
def test_exact_gqa_backward(batch, ratio, causal):
    check_backward(batch, ratio, causal, backward_operands(batch, ratio, causal))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                    reason="requires SM90 with 16-CTA clusters")
@pytest.mark.parametrize("ratio", (8, 16))
def test_cancellation_uses_aten_order(ratio):
    operands = backward_operands(1, ratio, True, cancellation=True)
    _, _, dv = _ops_gt().bwd_fp8_t(*operands)
    ref = fold_reference(dv, ratio)
    per_head = dv.unflatten(2, (2, ratio))
    serial = torch.zeros_like(ref.transpose(1, 2), dtype=torch.float32)
    for head in per_head.unbind(3):
        serial.add_(head)
    assert not torch.equal(ref, serial.bfloat16().transpose(1, 2))
    check_backward(1, ratio, True, operands)
