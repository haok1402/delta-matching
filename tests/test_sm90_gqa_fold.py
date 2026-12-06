"""FP64 fold reference checks for the D256 SM90 GQA backward."""
import pytest
import torch

from delta_matching.attn import _ops_gt
from delta_matching.core import _matched_delta_inkernel, blocks
from delta_matching.producers import doq_m17, quant_qkv_m17


def backward_operands(batch, ratio, causal):
    n, d, hkv = 4096, 256, 2
    hq = ratio * hkv
    opts = dict(device="cuda", dtype=torch.bfloat16)
    generator = torch.Generator(device="cuda").manual_seed(1)

    def random_input(*shape):
        return torch.randn(shape, generator=generator, **opts)

    q, k, v = (random_input(batch, h, n, d) for h in (hq, hkv, hkv))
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


def _unrounded_per_head(ops, operands, ratio):
    args = list(operands)
    # Give each query head its own copy of the same quantized KV operands.
    # The ratio-one reduction then exposes each FP32 fragment independently.
    for i, dim in ((2, 2), (3, 2), (6, 1)):
        args[i] = args[i].view(torch.uint8).repeat_interleave(ratio, dim).view(args[i].dtype)
    for i in (10, 11):
        args[i] = args[i].repeat_interleave(ratio, 1)
    return ops.bwd_fp8_t_gqa(*args, fp32_output=True)[1:]


def _relative_l2(actual, expected):
    return ((actual.double() - expected).norm() / expected.norm().clamp_min(1e-300)).item()


def check_backward(batch, ratio, causal, operands):
    ops = _ops_gt()
    ref_q, ref_k, ref_v = ops.bwd_fp8_t(*operands)
    dq, dk, dv = ops.bwd_fp8_t_gqa(*operands)
    assert dk.shape == dv.shape == (batch, 2, 4096, 256)
    assert dk.is_contiguous() and dv.is_contiguous()
    assert torch.equal(dq.view(torch.int16), ref_q.view(torch.int16))
    errors = []
    unrounded = _unrounded_per_head(ops, operands, ratio)
    for name, got, per_head, raw in zip(("dK", "dV"), (dk, dv), (ref_k, ref_v), unrounded):
        assert torch.equal(raw.bfloat16().transpose(1, 2).view(torch.int16), per_head.view(torch.int16)), name
        expected = raw.double().unflatten(1, (2, ratio)).sum(2)
        base = _relative_l2(fold_reference(per_head, ratio), expected)
        fused = _relative_l2(got, expected)
        assert fused <= base, f"{name}: G={ratio}, B={batch}, causal={causal}, {fused=} > {base=}"
        errors.extend((base, fused))
    return errors


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                    reason="requires SM90")
@pytest.mark.parametrize("causal", (True, False))
@pytest.mark.parametrize("ratio", (8, 16))
@pytest.mark.parametrize("batch", (1, 2, 4))
def test_gqa_backward_accuracy(batch, ratio, causal):
    check_backward(batch, ratio, causal, backward_operands(batch, ratio, causal))
