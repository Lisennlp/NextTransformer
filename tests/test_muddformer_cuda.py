"""CUDA Triton SSA chain parity for MUDDFormer: direct kernel math & full-model gradients vs ATen reference."""
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

import nexttransformer.methods.muddformer as mudd_mod
from nexttransformer.methods.muddformer.kernels import (
    _POSTNORM_EPS,
    fast_add_norm,
    fast_rope_norm_scale,
    fast_value_residual,
    mudd_init_chain,
    mudd_step_chain,
    mudd_step_norm_chain,
)
from nexttransformer.models.backbone import apply_rotary_emb, norm
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel parity")


def close_bf16(actual, expected, relative=0.01, norm_atol=0.0):
    a, b = actual.detach().float(), expected.detach().float()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    error = (a - b).norm() / b.norm().clamp_min(1e-8)
    assert (a - b).norm() <= relative * b.norm() + norm_atol, float(error)
    assert (a - b).abs().max() <= relative * 4 * b.abs().max().clamp_min(1e-8) + norm_atol + 1e-7


@pytest.mark.parametrize("width", [48, 96, 1536])
@pytest.mark.parametrize("mudd_postnorm", [True, False])
def test_ssa_chain_kernels_exact_parity(width, mudd_postnorm):
    torch.manual_seed(53)
    n = 26
    x0 = torch.randn(n, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y0 = torch.randn(n, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y1 = torch.randn(n, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dw0 = torch.randn(n, 4, 2, device="cuda", dtype=torch.float32, requires_grad=True)
    dw1 = torch.randn(n, 1, 3, device="cuda", dtype=torch.float32, requires_grad=True)
    g0 = (torch.randn(width, device="cuda", dtype=torch.float32) * 0.05).requires_grad_(True) if mudd_postnorm else None
    g1 = (torch.randn(width, device="cuda", dtype=torch.float32) * 0.05).requires_grad_(True) if mudd_postnorm else None

    xb0, hb, ghb = mudd_init_chain(x0, 2)
    h0_cur = (y0 + 0.1 * xb0).bfloat16()
    hq, hk, hv, xr = mudd_step_norm_chain(h0_cur, dw0, g0, hb, ghb, is_last=False, persist=True)
    h1_cur = (y1 + 0.1 * (hq + hk + hv + xr)).bfloat16()
    out_t = mudd_step_chain(h1_cur, dw1, g1, hb, ghb, is_last=True, persist=False)

    def post_norm(x, g):
        r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + _POSTNORM_EPS)
        return (x * r).bfloat16().float() * g

    s0 = x0.float()
    s1 = (y0 + 0.1 * x0).bfloat16().float()
    agg0 = [dw0[:, c, 0:1] * s0 + dw0[:, c, 1:2] * s1 for c in range(4)]
    if mudd_postnorm:
        nqkv_r = torch.stack([norm(agg0[c] + s1).bfloat16() for c in range(3)], 0)
        xr_r = (s1 + post_norm(agg0[3], g0)).bfloat16()
    else:
        nqkv_r = torch.stack([norm(agg0[c]).bfloat16() for c in range(3)], 0)
        xr_r = agg0[3].bfloat16()
    s2 = (y1 + 0.1 * (nqkv_r[0] + nqkv_r[1] + nqkv_r[2] + xr_r)).bfloat16().float()
    agg1 = dw1[:, 0, 0:1] * s0 + dw1[:, 0, 1:2] * s1 + dw1[:, 0, 2:3] * s2
    out_r = (s2 + post_norm(agg1, g1)).bfloat16() if mudd_postnorm else agg1.bfloat16()

    close_bf16(out_t, out_r, relative=0.002)
    inputs = (x0, y0, y1, dw0, dw1, g0, g1) if mudd_postnorm else (x0, y0, y1, dw0, dw1)
    grad = torch.randn_like(out_t)
    gt = torch.autograd.grad(out_t, inputs, grad)
    gr = torch.autograd.grad(out_r, inputs, grad)
    for a, b in zip(gt, gr):
        close_bf16(a, b, relative=0.008)


@pytest.mark.parametrize("layers,width,seq_len", [(2, 48, 7), (4, 96, 17), (4, 1536, 13)])
@pytest.mark.parametrize("mudd_postnorm", [True, False])
@pytest.mark.parametrize("ve_gate_source", ["v", "r"])
def test_cuda_ssa_chain_matches_reference(layers, width, seq_len, mudd_postnorm, ve_gate_source):
    base = debug_config("muddformer", sequence_len=seq_len)
    c = replace(
        base,
        layers=layers,
        width=width,
        heads=max(1, width // 64) if width >= 64 else 2,
        mlp_width=width * 4,
        options=dict(base.options, ve_gate_source=ve_gate_source, mudd_postnorm=mudd_postnorm),
    )
    model = build_model(c, "cuda", seed=19).train()
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(std=0.03)
            block.mlp.c_proj.weight.normal_(std=0.03)
        for name, p in model.named_parameters():
            if name.startswith("residual_maps."):
                scale = 0.1 if name.endswith((".static", ".post_norm_weight")) else 0.02
                p.add_(torch.randn_like(p) * scale)
    tokens = torch.randint(c.vocab_size, (2, seq_len), device="cuda")

    actual = model._ordinary_hidden(tokens)[0]
    with patch.object(mudd_mod, "_cuda_kernel_supported", return_value=False):
        expected = model._ordinary_hidden(tokens)[0]
    close_bf16(actual, expected, relative=0.025)

    params = [p for p in model.parameters() if p.requires_grad and p is not model.lm_head.weight]
    grad = torch.randn_like(actual)
    ga = torch.autograd.grad(actual, params, grad)
    gb = torch.autograd.grad(expected, params, grad)
    for a, b in zip(ga, gb):
        close_bf16(a, b, relative=0.10, norm_atol=0.02)
    error2 = sum((a.float() - b.float()).square().sum() for a, b in zip(ga, gb))
    reference2 = sum(b.float().square().sum() for b in gb)
    assert torch.sqrt(error2 / reference2) < 0.02


@pytest.mark.parametrize("width", [48, 1536])
def test_shell_fused_kernels_match_reference(width):
    torch.manual_seed(61)
    x = torch.randn(2, 17, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    d = torch.randn(2, 17, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    s_t, y_t = fast_add_norm(x, d)
    s_r = x + d
    y_r = norm(s_r)
    close_bf16(s_t, s_r, relative=0.002)
    close_bf16(y_t, y_r, relative=0.005)
    gs, gy = torch.randn_like(s_t), torch.randn_like(y_t)
    for a, b in zip(torch.autograd.grad((s_t, y_t), (x, d), (gs, gy)), torch.autograd.grad((s_r, y_r), (x, d), (gs, gy))):
        close_bf16(a, b, relative=0.008)

    z = torch.randn(2, 17, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    angles = torch.randn(1, 17, 1, 64, device="cuda", dtype=torch.float32)
    cos, sin = angles.cos().bfloat16().contiguous(), angles.sin().bfloat16().contiguous()
    rz_t = fast_rope_norm_scale(z, cos, sin)
    rz_r = norm(apply_rotary_emb(z, cos, sin)) * 1.2
    close_bf16(rz_t, rz_r, relative=0.005)
    gz = torch.randn_like(rz_t)
    close_bf16(torch.autograd.grad(rz_t, z, gz)[0], torch.autograd.grad(rz_r, z, gz)[0], relative=0.008)

    v = torch.randn(2, 17, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ve = torch.randn(2, 17, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gate = torch.randn(2, 17, 4, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    vr_t = fast_value_residual(v, gate, ve)
    vr_r = v + gate.unsqueeze(-1) * ve
    close_bf16(vr_t, vr_r, relative=0.002)
    gvr = torch.randn_like(vr_t)
    for a, b in zip(torch.autograd.grad(vr_t, (v, gate, ve), gvr), torch.autograd.grad(vr_r, (v, gate, ve), gvr)):
        close_bf16(a, b, relative=0.008)


@pytest.mark.parametrize("mudd_postnorm", [True, False])
def test_cuda_ssa_chain_eval_no_grad(mudd_postnorm):
    base = debug_config("muddformer", sequence_len=11)
    c = replace(base, layers=4, options=dict(base.options, mudd_postnorm=mudd_postnorm))
    model = build_model(c, "cuda", seed=23).eval()
    tokens = torch.randint(c.vocab_size, (2, 11), device="cuda")
    with torch.no_grad():
        actual = model(tokens)
        with patch.object(mudd_mod, "_cuda_kernel_supported", return_value=False):
            expected = model(tokens)
    close_bf16(actual, expected, relative=0.005)
