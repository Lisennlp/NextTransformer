"""Self-contained CUDA Triton kernels for MUDDFormer training & inference.

Adapted from the official Caiyun-AI/MUDDFormer PyTorch Triton engine (`pytorch/training/triton_ops.py`):
  1. Single contiguous `h_buf: [n_layer, N, D]` forward buffer and `grad_h_buf: [n_layer, N, D]` backward
     buffer carried through an SSA autograd chain (`mudd_init_chain` -> `mudd_step_norm_chain` / `mudd_step_chain`):
       - Zero O(L^2) temporary `dx` allocations and zero O(L^2) PyTorch `aten::add_` kernels.
       - Single pass over `h_buf` in backward computes both `ddw` and in-place `grad_h_buf[l] += dh`
         using single-warp shuffle reductions (`num_warps=1` for `BLOCK_D <= 2048`) with zero shared-memory barriers.
       - Separate `(hq, hk, hv, xr)` outputs avoid `select_backward` scatter copies.
  2. Fused parameter-free Q/K/V RMSNorm and optional Post-DA Norm (`mudd_postnorm=True`) inside both
     forward and backward kernels, using a tiny persistent CTA reduction for `d_post_gamma`.
  3. Self-contained fused `fast_add_norm`, `fast_rope_norm_scale`, and `fast_value_residual` kernels
     for the multiway attention/MLP shell without importing `nexttransformer.runtime.speedups`.

CPU execution and FakeTensor cost audits never call this module; they execute the pure ATen reference
in `nexttransformer/methods/muddformer/__init__.py`.
"""
import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl

from nexttransformer.models import backbone

_RMS_EPS = float(torch.finfo(torch.float32).eps)
_POSTNORM_EPS = 1e-6


def _fwd_warps(block_d: int) -> int:
    return 2 if block_d <= 2048 else 4


def _bwd_warps(block_d: int) -> int:
    # Single-warp shuffle reductions eliminate all cross-warp __syncthreads() stalls inside the depth loop.
    return 1 if block_d <= 2048 else 4


# ------------------------------------------------------------------------------
# Self-contained fused shell kernels (AddNorm, RopeNormScale, ValueResidual)
# ------------------------------------------------------------------------------

@triton.jit
def _add_norm_fwd_kernel(x_ptr, d_ptr, s_ptr, y_ptr, rstd_ptr, N, D: tl.constexpr, eps, BLOCK_D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    idx = row * D + offs
    x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(d_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    s_bf = (x + d).to(tl.bfloat16)
    tl.store(s_ptr + idx, s_bf, mask=mask)
    s = s_bf.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(s * s, axis=0) * (1.0 / D) + eps)
    tl.store(rstd_ptr + row, rstd)
    tl.store(y_ptr + idx, (s * rstd).to(tl.bfloat16), mask=mask)


@triton.jit
def _add_norm_bwd_kernel(gs_ptr, gy_ptr, y_ptr, rstd_ptr, dx_ptr, N, D: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    idx = row * D + offs
    gs = tl.load(gs_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    gy = tl.load(gy_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    dy = rstd * (gy - y * (tl.sum(gy * y, axis=0) * (1.0 / D)))
    tl.store(dx_ptr + idx, (gs + dy).to(tl.bfloat16), mask=mask)


class _FusedAddNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, d):
        n, dim = x.numel() // x.shape[-1], x.shape[-1]
        s = torch.empty_like(x)
        y = torch.empty_like(x)
        rstd = torch.empty((n,), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(dim)
        _add_norm_fwd_kernel[(n,)](
            x, d, s, y, rstd, n, dim, _RMS_EPS, block_d, num_warps=4 if block_d <= 2048 else 8
        )
        ctx.save_for_backward(y, rstd)
        return s, y

    @staticmethod
    @once_differentiable
    def backward(ctx, gs, gy):
        y, rstd = ctx.saved_tensors
        n, dim = y.numel() // y.shape[-1], y.shape[-1]
        dx = torch.empty_like(y)
        block_d = triton.next_power_of_2(dim)
        _add_norm_bwd_kernel[(n,)](
            gs.contiguous(), gy.contiguous(), y, rstd, dx, n, dim, block_d,
            num_warps=4 if block_d <= 2048 else 8,
        )
        return dx, dx


def fast_add_norm(x: torch.Tensor, d: torch.Tensor):
    """Fused `(x + d, norm(x + d))` on CUDA BF16."""
    dim = x.shape[-1]
    if (
        x.is_cuda and x.dtype == torch.bfloat16 and d.is_cuda and d.dtype == torch.bfloat16
        and d.shape == x.shape and dim <= 4096 and x.is_contiguous() and d.is_contiguous()
    ):
        return _FusedAddNorm.apply(x, d)
    s = x + d
    return s, backbone.norm(s)


@triton.jit
def _rope_norm_scale_fwd_kernel(
    x_ptr, cos_ptr, sin_ptr, y_ptr, rstd_ptr, M, T, H, eps, scale,
    HALF: tl.constexpr, ROWS: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    t_idx = (rows // H) % T
    j = tl.arange(0, HALF)
    base = rows[:, None] * (2 * HALF) + j[None, :]
    cs_idx = t_idx[:, None] * HALF + j[None, :]
    m2d = live[:, None]

    x1 = tl.load(x_ptr + base, mask=m2d, other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + base + HALF, mask=m2d, other=0.0).to(tl.float32)
    c = tl.load(cos_ptr + cs_idx, mask=m2d, other=0.0).to(tl.float32)
    s = tl.load(sin_ptr + cs_idx, mask=m2d, other=0.0).to(tl.float32)

    r1 = ((x1 * c).to(tl.bfloat16).to(tl.float32) + (x2 * s).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    r2 = ((x1 * (-s)).to(tl.bfloat16).to(tl.float32) + (x2 * c).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    mean_sq = (tl.sum(r1 * r1 + r2 * r2, axis=1)) * (1.0 / (2 * HALF))
    rstd = tl.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + rows, rstd, mask=live)
    n1 = (r1 * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
    n2 = (r2 * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
    tl.store(y_ptr + base, (n1 * scale).to(tl.bfloat16), mask=m2d)
    tl.store(y_ptr + base + HALF, (n2 * scale).to(tl.bfloat16), mask=m2d)


@triton.jit
def _rope_norm_scale_bwd_kernel(
    g_ptr, x_ptr, cos_ptr, sin_ptr, rstd_ptr, dx_ptr, M, T, H, scale,
    HALF: tl.constexpr, ROWS: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    t_idx = (rows // H) % T
    j = tl.arange(0, HALF)
    base = rows[:, None] * (2 * HALF) + j[None, :]
    cs_idx = t_idx[:, None] * HALF + j[None, :]
    m2d = live[:, None]

    g1 = (tl.load(g_ptr + base, mask=m2d, other=0.0).to(tl.float32) * scale).to(tl.bfloat16).to(tl.float32)
    g2 = (tl.load(g_ptr + base + HALF, mask=m2d, other=0.0).to(tl.float32) * scale).to(tl.bfloat16).to(tl.float32)
    x1 = tl.load(x_ptr + base, mask=m2d, other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + base + HALF, mask=m2d, other=0.0).to(tl.float32)
    c = tl.load(cos_ptr + cs_idx, mask=m2d, other=0.0).to(tl.float32)
    s = tl.load(sin_ptr + cs_idx, mask=m2d, other=0.0).to(tl.float32)
    r1 = ((x1 * c).to(tl.bfloat16).to(tl.float32) + (x2 * s).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    r2 = ((x1 * (-s)).to(tl.bfloat16).to(tl.float32) + (x2 * c).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    rstd = tl.load(rstd_ptr + rows, mask=live, other=0.0)[:, None]
    xh1 = r1 * rstd
    xh2 = r2 * rstd

    dot = tl.sum(g1 * xh1 + g2 * xh2, axis=1)[:, None] * (1.0 / (2 * HALF))
    dr1 = (rstd * (g1 - xh1 * dot)).to(tl.bfloat16).to(tl.float32)
    dr2 = (rstd * (g2 - xh2 * dot)).to(tl.bfloat16).to(tl.float32)

    dx1 = dr1 * c - dr2 * s
    dx2 = dr1 * s + dr2 * c
    tl.store(dx_ptr + base, dx1.to(tl.bfloat16), mask=m2d)
    tl.store(dx_ptr + base + HALF, dx2.to(tl.bfloat16), mask=m2d)


class _FusedRopeNormScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin, scale):
        b, t, h, d = x.shape
        m = b * t * h
        y = torch.empty_like(x)
        rstd = torch.empty((m,), device=x.device, dtype=torch.float32)
        rows = 16
        _rope_norm_scale_fwd_kernel[(triton.cdiv(m, rows),)](
            x, cos, sin, y, rstd, m, t, h, _RMS_EPS, scale, HALF=d // 2, ROWS=rows,
            num_warps=4, enable_fp_fusion=False,
        )
        ctx.save_for_backward(x, cos, sin, rstd)
        ctx.scale = scale
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        x, cos, sin, rstd = ctx.saved_tensors
        b, t, h, d = x.shape
        m = b * t * h
        dx = torch.empty_like(x)
        rows = 16
        _rope_norm_scale_bwd_kernel[(triton.cdiv(m, rows),)](
            g.contiguous(), x, cos, sin, rstd, dx, m, t, h, ctx.scale, HALF=d // 2, ROWS=rows, num_warps=4
        )
        return dx, None, None, None


def fast_rope_norm_scale(z: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Fused `norm(apply_rotary_emb(z, cos, sin)) * 1.2` for `[B, T, H, D]` with power-of-two `D`."""
    d = z.shape[-1]
    if (
        z.is_cuda and z.dtype == torch.bfloat16 and z.ndim == 4
        and d >= 16 and d <= 256 and (d & (d - 1)) == 0
        and z.is_contiguous() and cos.is_contiguous() and sin.is_contiguous()
    ):
        return _FusedRopeNormScale.apply(z, cos, sin, 1.2)
    return backbone.norm(backbone.apply_rotary_emb(z, cos, sin)) * 1.2


@triton.jit
def _value_residual_fwd_kernel(v_ptr, gate_ptr, ve_ptr, out_ptr, M, D: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    j = tl.arange(0, D)
    idx = rows[:, None] * D + j[None, :]
    m2d = live[:, None]
    v = tl.load(v_ptr + idx, mask=m2d, other=0.0).to(tl.float32)
    ve = tl.load(ve_ptr + idx, mask=m2d, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + rows, mask=live, other=0.0).to(tl.float32)[:, None]
    tl.store(out_ptr + idx, (v + (g * ve).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16), mask=m2d)


@triton.jit
def _value_residual_bwd_kernel(go_ptr, gate_ptr, ve_ptr, dg_ptr, dve_ptr, M, D: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    j = tl.arange(0, D)
    idx = rows[:, None] * D + j[None, :]
    m2d = live[:, None]
    go = tl.load(go_ptr + idx, mask=m2d, other=0.0).to(tl.float32)
    ve = tl.load(ve_ptr + idx, mask=m2d, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + rows, mask=live, other=0.0).to(tl.float32)[:, None]
    tl.store(dve_ptr + idx, (go * g).to(tl.bfloat16), mask=m2d)
    tl.store(dg_ptr + rows, tl.sum(go * ve, axis=1).to(tl.bfloat16), mask=live)


class _FusedValueResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, gate, ve):
        m, d = v.numel() // v.shape[-1], v.shape[-1]
        out = torch.empty_like(v)
        rows = 16
        _value_residual_fwd_kernel[(triton.cdiv(m, rows),)](
            v, gate, ve, out, m, D=d, ROWS=rows, num_warps=4, enable_fp_fusion=False
        )
        ctx.save_for_backward(gate, ve)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, go):
        gate, ve = ctx.saved_tensors
        m, d = ve.numel() // ve.shape[-1], ve.shape[-1]
        go_c = go.contiguous()
        dg = torch.empty_like(gate)
        dve = torch.empty_like(ve)
        rows = 16
        _value_residual_bwd_kernel[(triton.cdiv(m, rows),)](
            go_c, gate, ve, dg, dve, m, D=d, ROWS=rows, num_warps=4
        )
        return go_c, dg, dve


def fast_value_residual(v: torch.Tensor, gate: torch.Tensor, ve: torch.Tensor):
    """Fused `v + gate.unsqueeze(-1) * ve` for `[B, T, H, D]` with power-of-two `D`."""
    d = v.shape[-1]
    if (
        v.is_cuda and v.dtype == torch.bfloat16 and ve.is_cuda and ve.dtype == torch.bfloat16
        and gate.dtype == v.dtype and d <= 256 and (d & (d - 1)) == 0
        and v.is_contiguous() and ve.is_contiguous() and gate.is_contiguous()
    ):
        return _FusedValueResidual.apply(v, gate, ve)
    return v + gate.unsqueeze(-1) * ve


# ------------------------------------------------------------------------------
# Contiguous-buffer SSA MUDDFormer depth-aggregation kernels
# ------------------------------------------------------------------------------

@triton.jit
def _mudd_step_fwd_4_kernel(
    h_buf_ptr,
    h_cur_ptr,
    dw_ptr,
    post_gamma_ptr,
    out_q_ptr,
    out_k_ptr,
    out_v_ptr,
    out_r_ptr,
    xhat_ptr,
    rstd_ptr,
    N,
    D: tl.constexpr,
    rms_eps,
    post_eps,
    L_CUR: tl.constexpr,
    BLOCK_D: tl.constexpr,
    POSTNORM: tl.constexpr,
    PERSIST: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    row_off = pid_n * D
    n64 = tl.cast(N, tl.int64)
    plane_stride = n64 * D
    dw_base = pid_n * (4 * L_CUR)
    last_l = L_CUR - 1
    inv_D = 1.0 / D

    acc0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for l in range(last_l):
        h_val = tl.load(h_buf_ptr + l * plane_stride + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        w0 = tl.load(dw_ptr + dw_base + 0 * L_CUR + l).to(tl.float32)
        w1 = tl.load(dw_ptr + dw_base + 1 * L_CUR + l).to(tl.float32)
        w2 = tl.load(dw_ptr + dw_base + 2 * L_CUR + l).to(tl.float32)
        w3 = tl.load(dw_ptr + dw_base + 3 * L_CUR + l).to(tl.float32)
        acc0 += w0 * h_val
        acc1 += w1 * h_val
        acc2 += w2 * h_val
        acc3 += w3 * h_val

    h_cur_raw = tl.load(h_cur_ptr + row_off + d_offs, mask=d_mask, other=0.0)
    if PERSIST:
        tl.store(h_buf_ptr + last_l * plane_stride + row_off + d_offs, h_cur_raw, mask=d_mask)
    h_cur_f = h_cur_raw.to(tl.float32)
    w0 = tl.load(dw_ptr + dw_base + 0 * L_CUR + last_l).to(tl.float32)
    w1 = tl.load(dw_ptr + dw_base + 1 * L_CUR + last_l).to(tl.float32)
    w2 = tl.load(dw_ptr + dw_base + 2 * L_CUR + last_l).to(tl.float32)
    w3 = tl.load(dw_ptr + dw_base + 3 * L_CUR + last_l).to(tl.float32)
    acc0 += w0 * h_cur_f
    acc1 += w1 * h_cur_f
    acc2 += w2 * h_cur_f
    acc3 += w3 * h_cur_f

    if POSTNORM:
        acc0 = acc0 + h_cur_f
        acc1 = acc1 + h_cur_f
        acc2 = acc2 + h_cur_f

    rstd0 = tl.rsqrt(tl.sum(acc0 * acc0, axis=0) * inv_D + rms_eps)
    rstd1 = tl.rsqrt(tl.sum(acc1 * acc1, axis=0) * inv_D + rms_eps)
    rstd2 = tl.rsqrt(tl.sum(acc2 * acc2, axis=0) * inv_D + rms_eps)
    tl.store(rstd_ptr + 0 * n64 + pid_n, rstd0)
    tl.store(rstd_ptr + 1 * n64 + pid_n, rstd1)
    tl.store(rstd_ptr + 2 * n64 + pid_n, rstd2)
    tl.store(out_q_ptr + row_off + d_offs, (acc0 * rstd0).to(tl.bfloat16), mask=d_mask)
    tl.store(out_k_ptr + row_off + d_offs, (acc1 * rstd1).to(tl.bfloat16), mask=d_mask)
    tl.store(out_v_ptr + row_off + d_offs, (acc2 * rstd2).to(tl.bfloat16), mask=d_mask)

    if POSTNORM:
        g3 = tl.load(post_gamma_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        rstd3 = tl.rsqrt(tl.sum(acc3 * acc3, axis=0) * inv_D + post_eps)
        tl.store(rstd_ptr + 3 * n64 + pid_n, rstd3)
        xhat3 = (acc3 * rstd3).to(tl.bfloat16)
        tl.store(xhat_ptr + row_off + d_offs, xhat3, mask=d_mask)
        tl.store(out_r_ptr + row_off + d_offs, (h_cur_f + xhat3.to(tl.float32) * g3).to(tl.bfloat16), mask=d_mask)
    else:
        tl.store(out_r_ptr + row_off + d_offs, acc3.to(tl.bfloat16), mask=d_mask)


@triton.jit
def _mudd_step_fwd_1_kernel(
    h_buf_ptr,
    h_cur_ptr,
    dw_ptr,
    post_gamma_ptr,
    out_ptr,
    xhat_ptr,
    rstd_ptr,
    N,
    D: tl.constexpr,
    post_eps,
    L_CUR: tl.constexpr,
    BLOCK_D: tl.constexpr,
    POSTNORM: tl.constexpr,
    PERSIST: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    row_off = pid_n * D
    n64 = tl.cast(N, tl.int64)
    plane_stride = n64 * D
    dw_base = pid_n * L_CUR
    last_l = L_CUR - 1
    inv_D = 1.0 / D

    acc0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for l in range(last_l):
        h_val = tl.load(h_buf_ptr + l * plane_stride + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        w0 = tl.load(dw_ptr + dw_base + l).to(tl.float32)
        acc0 += w0 * h_val

    h_cur_raw = tl.load(h_cur_ptr + row_off + d_offs, mask=d_mask, other=0.0)
    if PERSIST:
        tl.store(h_buf_ptr + last_l * plane_stride + row_off + d_offs, h_cur_raw, mask=d_mask)
    h_cur_f = h_cur_raw.to(tl.float32)
    w0 = tl.load(dw_ptr + dw_base + last_l).to(tl.float32)
    acc0 += w0 * h_cur_f
    if POSTNORM:
        g0 = tl.load(post_gamma_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        rstd0 = tl.rsqrt(tl.sum(acc0 * acc0, axis=0) * inv_D + post_eps)
        tl.store(rstd_ptr + pid_n, rstd0)
        xhat0 = (acc0 * rstd0).to(tl.bfloat16)
        tl.store(xhat_ptr + row_off + d_offs, xhat0, mask=d_mask)
        tl.store(out_ptr + row_off + d_offs, (h_cur_f + xhat0.to(tl.float32) * g0).to(tl.bfloat16), mask=d_mask)
    else:
        tl.store(out_ptr + row_off + d_offs, acc0.to(tl.bfloat16), mask=d_mask)


@triton.jit
def _postnorm_dgamma_kernel(
    do_ptr,
    xhat_ptr,
    partial_dg_ptr,
    N,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Persistent CTA reduction for `d_post_gamma = sum_n (do[n] * xhat[n])`."""
    bid = tl.program_id(0).to(tl.int64)
    grid_n = tl.num_programs(0).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    pid_n = bid
    while pid_n < N:
        row = pid_n * D + d_offs
        do = tl.load(do_ptr + row, mask=d_mask, other=0.0).to(tl.float32)
        xhat = tl.load(xhat_ptr + row, mask=d_mask, other=0.0).to(tl.float32)
        acc += do * xhat
        pid_n += grid_n
    tl.store(partial_dg_ptr + bid * D + d_offs, acc, mask=d_mask)


@triton.jit
def _mudd_step_bwd_4_kernel(
    do_q_ptr,
    do_k_ptr,
    do_v_ptr,
    do_r_ptr,
    out_q_ptr,
    out_k_ptr,
    out_v_ptr,
    xhat_ptr,
    rstd_ptr,
    post_gamma_ptr,
    dw_ptr,
    h_buf_ptr,
    h_cur_ptr,
    grad_h_buf_ptr,
    ddw_ptr,
    dh_cur_ptr,
    N,
    D: tl.constexpr,
    L_CUR: tl.constexpr,
    BLOCK_D: tl.constexpr,
    POSTNORM: tl.constexpr,
    IS_LAST: tl.constexpr,
    PERSIST: tl.constexpr,
):
    """Single-pass in-place 4-way MUDD backward with fused Q/K/V RMSNorm and optional Post-DA Norm."""
    pid_n = tl.program_id(0).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    row_off = pid_n * D
    n64 = tl.cast(N, tl.int64)
    plane_stride = n64 * D
    dw_base = pid_n * (4 * L_CUR)
    last_l = L_CUR - 1
    inv_D = 1.0 / D

    dx0 = tl.load(do_q_ptr + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    y0 = tl.load(out_q_ptr + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    r0 = tl.load(rstd_ptr + 0 * n64 + pid_n)
    dx0 = r0 * (dx0 - y0 * (tl.sum(dx0 * y0, axis=0) * inv_D))

    dx1 = tl.load(do_k_ptr + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    y1 = tl.load(out_k_ptr + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    r1 = tl.load(rstd_ptr + 1 * n64 + pid_n)
    dx1 = r1 * (dx1 - y1 * (tl.sum(dx1 * y1, axis=0) * inv_D))

    dx2 = tl.load(do_v_ptr + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    y2 = tl.load(out_v_ptr + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    r2 = tl.load(rstd_ptr + 2 * n64 + pid_n)
    dx2 = r2 * (dx2 - y2 * (tl.sum(dx2 * y2, axis=0) * inv_D))

    do_r = tl.load(do_r_ptr + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    if POSTNORM:
        g3 = tl.load(post_gamma_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        xhat3 = tl.load(xhat_ptr + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        r3 = tl.load(rstd_ptr + 3 * n64 + pid_n)
        do_g = do_r * g3
        dx3 = r3 * (do_g - xhat3 * (tl.sum(do_g * xhat3, axis=0) * inv_D))
    else:
        dx3 = do_r

    for l in range(last_l):
        h_val = tl.load(h_buf_ptr + l * plane_stride + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        w0 = tl.load(dw_ptr + dw_base + 0 * L_CUR + l).to(tl.float32)
        w1 = tl.load(dw_ptr + dw_base + 1 * L_CUR + l).to(tl.float32)
        w2 = tl.load(dw_ptr + dw_base + 2 * L_CUR + l).to(tl.float32)
        w3 = tl.load(dw_ptr + dw_base + 3 * L_CUR + l).to(tl.float32)

        tl.store(ddw_ptr + dw_base + 0 * L_CUR + l, tl.sum(dx0 * h_val, axis=0))
        tl.store(ddw_ptr + dw_base + 1 * L_CUR + l, tl.sum(dx1 * h_val, axis=0))
        tl.store(ddw_ptr + dw_base + 2 * L_CUR + l, tl.sum(dx2 * h_val, axis=0))
        tl.store(ddw_ptr + dw_base + 3 * L_CUR + l, tl.sum(dx3 * h_val, axis=0))

        dh = dx0 * w0 + dx1 * w1 + dx2 * w2 + dx3 * w3
        gh_addr = grad_h_buf_ptr + l * plane_stride + row_off + d_offs
        if IS_LAST:
            tl.store(gh_addr, dh.to(tl.bfloat16), mask=d_mask)
        else:
            prev = tl.load(gh_addr, mask=d_mask, other=0.0).to(tl.float32)
            tl.store(gh_addr, (prev + dh).to(tl.bfloat16), mask=d_mask)

    if PERSIST:
        h_val = tl.load(h_buf_ptr + last_l * plane_stride + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    else:
        h_val = tl.load(h_cur_ptr + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    w0 = tl.load(dw_ptr + dw_base + 0 * L_CUR + last_l).to(tl.float32)
    w1 = tl.load(dw_ptr + dw_base + 1 * L_CUR + last_l).to(tl.float32)
    w2 = tl.load(dw_ptr + dw_base + 2 * L_CUR + last_l).to(tl.float32)
    w3 = tl.load(dw_ptr + dw_base + 3 * L_CUR + last_l).to(tl.float32)
    tl.store(ddw_ptr + dw_base + 0 * L_CUR + last_l, tl.sum(dx0 * h_val, axis=0))
    tl.store(ddw_ptr + dw_base + 1 * L_CUR + last_l, tl.sum(dx1 * h_val, axis=0))
    tl.store(ddw_ptr + dw_base + 2 * L_CUR + last_l, tl.sum(dx2 * h_val, axis=0))
    tl.store(ddw_ptr + dw_base + 3 * L_CUR + last_l, tl.sum(dx3 * h_val, axis=0))
    dh = dx0 * w0 + dx1 * w1 + dx2 * w2 + dx3 * w3
    if POSTNORM:
        dh = dh + dx0 + dx1 + dx2 + do_r
    if IS_LAST or (not PERSIST):
        tl.store(dh_cur_ptr + row_off + d_offs, dh.to(tl.bfloat16), mask=d_mask)
    else:
        prev = tl.load(grad_h_buf_ptr + last_l * plane_stride + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        tl.store(dh_cur_ptr + row_off + d_offs, (prev + dh).to(tl.bfloat16), mask=d_mask)


@triton.jit
def _mudd_step_bwd_4_strip_kernel(
    do_q_ptr,
    do_k_ptr,
    do_v_ptr,
    do_r_ptr,
    out_q_ptr,
    out_k_ptr,
    out_v_ptr,
    xhat_ptr,
    rstd_ptr,
    post_gamma_ptr,
    dw_ptr,
    h_buf_ptr,
    h_cur_ptr,
    grad_h_buf_ptr,
    ddw_ptr,
    dh_cur_ptr,
    N,
    D: tl.constexpr,
    L_CUR: tl.constexpr,
    STRIP: tl.constexpr,
    N_STRIPS: tl.constexpr,
    POSTNORM: tl.constexpr,
    IS_LAST: tl.constexpr,
    PERSIST: tl.constexpr,
):
    """Zero-spill exact-strip 4-way MUDD backward for widths divisible by 512 (e.g. D=1536 = 3x512)."""
    pid_n = tl.program_id(0).to(tl.int64)
    n64 = tl.cast(N, tl.int64)
    plane_stride = n64 * D
    dw_base = pid_n * (4 * L_CUR)
    last_l = L_CUR - 1
    inv_D = 1.0 / D

    dot0 = 0.0
    dot1 = 0.0
    dot2 = 0.0
    dot3 = 0.0
    for k in tl.static_range(N_STRIPS):
        d_offs = k * STRIP + tl.arange(0, STRIP)
        off = pid_n * D + d_offs
        dot0 += tl.sum(tl.load(do_q_ptr + off).to(tl.float32) * tl.load(out_q_ptr + off).to(tl.float32), axis=0)
        dot1 += tl.sum(tl.load(do_k_ptr + off).to(tl.float32) * tl.load(out_k_ptr + off).to(tl.float32), axis=0)
        dot2 += tl.sum(tl.load(do_v_ptr + off).to(tl.float32) * tl.load(out_v_ptr + off).to(tl.float32), axis=0)
        if POSTNORM:
            g3 = tl.load(post_gamma_ptr + d_offs).to(tl.float32)
            dot3 += tl.sum(tl.load(do_r_ptr + off).to(tl.float32) * g3 * tl.load(xhat_ptr + off).to(tl.float32), axis=0)
    dot0 *= inv_D
    dot1 *= inv_D
    dot2 *= inv_D
    dot3 *= inv_D
    r0 = tl.load(rstd_ptr + 0 * n64 + pid_n)
    r1 = tl.load(rstd_ptr + 1 * n64 + pid_n)
    r2 = tl.load(rstd_ptr + 2 * n64 + pid_n)
    r3 = tl.load(rstd_ptr + 3 * n64 + pid_n) if POSTNORM else 1.0

    for k in tl.static_range(N_STRIPS):
        d_offs = k * STRIP + tl.arange(0, STRIP)
        off = pid_n * D + d_offs
        dx0 = r0 * (tl.load(do_q_ptr + off).to(tl.float32) - tl.load(out_q_ptr + off).to(tl.float32) * dot0)
        dx1 = r1 * (tl.load(do_k_ptr + off).to(tl.float32) - tl.load(out_k_ptr + off).to(tl.float32) * dot1)
        dx2 = r2 * (tl.load(do_v_ptr + off).to(tl.float32) - tl.load(out_v_ptr + off).to(tl.float32) * dot2)
        do_r = tl.load(do_r_ptr + off).to(tl.float32)
        if POSTNORM:
            g3 = tl.load(post_gamma_ptr + d_offs).to(tl.float32)
            dx3 = r3 * (do_r * g3 - tl.load(xhat_ptr + off).to(tl.float32) * dot3)
        else:
            dx3 = do_r

        for l in range(last_l):
            h_val = tl.load(h_buf_ptr + l * plane_stride + off).to(tl.float32)
            w0 = tl.load(dw_ptr + dw_base + 0 * L_CUR + l).to(tl.float32)
            w1 = tl.load(dw_ptr + dw_base + 1 * L_CUR + l).to(tl.float32)
            w2 = tl.load(dw_ptr + dw_base + 2 * L_CUR + l).to(tl.float32)
            w3 = tl.load(dw_ptr + dw_base + 3 * L_CUR + l).to(tl.float32)
            s0 = tl.sum(dx0 * h_val, axis=0)
            s1 = tl.sum(dx1 * h_val, axis=0)
            s2 = tl.sum(dx2 * h_val, axis=0)
            s3 = tl.sum(dx3 * h_val, axis=0)
            if k == 0:
                tl.store(ddw_ptr + dw_base + 0 * L_CUR + l, s0)
                tl.store(ddw_ptr + dw_base + 1 * L_CUR + l, s1)
                tl.store(ddw_ptr + dw_base + 2 * L_CUR + l, s2)
                tl.store(ddw_ptr + dw_base + 3 * L_CUR + l, s3)
            else:
                tl.store(ddw_ptr + dw_base + 0 * L_CUR + l, tl.load(ddw_ptr + dw_base + 0 * L_CUR + l) + s0)
                tl.store(ddw_ptr + dw_base + 1 * L_CUR + l, tl.load(ddw_ptr + dw_base + 1 * L_CUR + l) + s1)
                tl.store(ddw_ptr + dw_base + 2 * L_CUR + l, tl.load(ddw_ptr + dw_base + 2 * L_CUR + l) + s2)
                tl.store(ddw_ptr + dw_base + 3 * L_CUR + l, tl.load(ddw_ptr + dw_base + 3 * L_CUR + l) + s3)
            dh = dx0 * w0 + dx1 * w1 + dx2 * w2 + dx3 * w3
            gh_addr = grad_h_buf_ptr + l * plane_stride + off
            if IS_LAST:
                tl.store(gh_addr, dh.to(tl.bfloat16))
            else:
                prev = tl.load(gh_addr).to(tl.float32)
                tl.store(gh_addr, (prev + dh).to(tl.bfloat16))

        if PERSIST:
            h_val = tl.load(h_buf_ptr + last_l * plane_stride + off).to(tl.float32)
        else:
            h_val = tl.load(h_cur_ptr + off).to(tl.float32)
        w0 = tl.load(dw_ptr + dw_base + 0 * L_CUR + last_l).to(tl.float32)
        w1 = tl.load(dw_ptr + dw_base + 1 * L_CUR + last_l).to(tl.float32)
        w2 = tl.load(dw_ptr + dw_base + 2 * L_CUR + last_l).to(tl.float32)
        w3 = tl.load(dw_ptr + dw_base + 3 * L_CUR + last_l).to(tl.float32)
        s0 = tl.sum(dx0 * h_val, axis=0)
        s1 = tl.sum(dx1 * h_val, axis=0)
        s2 = tl.sum(dx2 * h_val, axis=0)
        s3 = tl.sum(dx3 * h_val, axis=0)
        if k == 0:
            tl.store(ddw_ptr + dw_base + 0 * L_CUR + last_l, s0)
            tl.store(ddw_ptr + dw_base + 1 * L_CUR + last_l, s1)
            tl.store(ddw_ptr + dw_base + 2 * L_CUR + last_l, s2)
            tl.store(ddw_ptr + dw_base + 3 * L_CUR + last_l, s3)
        else:
            tl.store(ddw_ptr + dw_base + 0 * L_CUR + last_l, tl.load(ddw_ptr + dw_base + 0 * L_CUR + last_l) + s0)
            tl.store(ddw_ptr + dw_base + 1 * L_CUR + last_l, tl.load(ddw_ptr + dw_base + 1 * L_CUR + last_l) + s1)
            tl.store(ddw_ptr + dw_base + 2 * L_CUR + last_l, tl.load(ddw_ptr + dw_base + 2 * L_CUR + last_l) + s2)
            tl.store(ddw_ptr + dw_base + 3 * L_CUR + last_l, tl.load(ddw_ptr + dw_base + 3 * L_CUR + last_l) + s3)
        dh = dx0 * w0 + dx1 * w1 + dx2 * w2 + dx3 * w3
        if POSTNORM:
            dh = dh + dx0 + dx1 + dx2 + do_r
        if IS_LAST or (not PERSIST):
            tl.store(dh_cur_ptr + off, dh.to(tl.bfloat16))
        else:
            prev = tl.load(grad_h_buf_ptr + last_l * plane_stride + off).to(tl.float32)
            tl.store(dh_cur_ptr + off, (prev + dh).to(tl.bfloat16))


@triton.jit
def _mudd_step_bwd_1_kernel(
    do_ptr,
    xhat_ptr,
    rstd_ptr,
    post_gamma_ptr,
    dw_ptr,
    h_buf_ptr,
    h_cur_ptr,
    grad_h_buf_ptr,
    ddw_ptr,
    dh_cur_ptr,
    N,
    D: tl.constexpr,
    L_CUR: tl.constexpr,
    BLOCK_D: tl.constexpr,
    POSTNORM: tl.constexpr,
    IS_LAST: tl.constexpr,
    PERSIST: tl.constexpr,
):
    """Single-pass in-place 1-way terminal MUDD backward with optional Post-DA Norm."""
    pid_n = tl.program_id(0).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    row_off = pid_n * D
    n64 = tl.cast(N, tl.int64)
    plane_stride = n64 * D
    dw_base = pid_n * L_CUR
    last_l = L_CUR - 1
    inv_D = 1.0 / D

    do0 = tl.load(do_ptr + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    if POSTNORM:
        g0 = tl.load(post_gamma_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        xhat0 = tl.load(xhat_ptr + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        r0 = tl.load(rstd_ptr + pid_n)
        do_g = do0 * g0
        dx0 = r0 * (do_g - xhat0 * (tl.sum(do_g * xhat0, axis=0) * inv_D))
    else:
        dx0 = do0

    for l in range(last_l):
        h_val = tl.load(h_buf_ptr + l * plane_stride + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        w0 = tl.load(dw_ptr + dw_base + l).to(tl.float32)
        tl.store(ddw_ptr + dw_base + l, tl.sum(dx0 * h_val, axis=0))
        dh = dx0 * w0
        gh_addr = grad_h_buf_ptr + l * plane_stride + row_off + d_offs
        if IS_LAST:
            tl.store(gh_addr, dh.to(tl.bfloat16), mask=d_mask)
        else:
            prev = tl.load(gh_addr, mask=d_mask, other=0.0).to(tl.float32)
            tl.store(gh_addr, (prev + dh).to(tl.bfloat16), mask=d_mask)

    if PERSIST:
        h_val = tl.load(h_buf_ptr + last_l * plane_stride + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    else:
        h_val = tl.load(h_cur_ptr + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    w0 = tl.load(dw_ptr + dw_base + last_l).to(tl.float32)
    tl.store(ddw_ptr + dw_base + last_l, tl.sum(dx0 * h_val, axis=0))
    dh = dx0 * w0
    if POSTNORM:
        dh = dh + do0
    if IS_LAST or (not PERSIST):
        tl.store(dh_cur_ptr + row_off + d_offs, dh.to(tl.bfloat16), mask=d_mask)
    else:
        prev = tl.load(grad_h_buf_ptr + last_l * plane_stride + row_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        tl.store(dh_cur_ptr + row_off + d_offs, (prev + dh).to(tl.bfloat16), mask=d_mask)


def _compute_postnorm_dgamma(do_tensor: torch.Tensor, xhat: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    n, d = do_tensor.shape
    num_ctas = min(n, 132)
    block_d = triton.next_power_of_2(d)
    partial = torch.empty((num_ctas, d), device=do_tensor.device, dtype=torch.float32)
    _postnorm_dgamma_kernel[(num_ctas,)](
        do_tensor, xhat, partial, n, d, block_d, num_warps=4 if block_d <= 1024 else 8
    )
    dg = partial.sum(dim=0)
    return dg if dg.dtype == target_dtype else dg.to(target_dtype)


class _InitSlot(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x0_flat, h_buf, grad_h_buf):
        h_buf[0].copy_(x0_flat)
        ctx.grad_h_buf = grad_h_buf
        return x0_flat.clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, d_x_b0):
        return d_x_b0 + ctx.grad_h_buf[0], None, None


class _StepNormChain(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h_cur, dw, post_gamma, h_buf, grad_h_buf, is_last, persist):
        h_cur_c = h_cur.contiguous()
        dw_c = dw.contiguous()
        use_postnorm = post_gamma is not None
        gamma_c = post_gamma.contiguous() if use_postnorm else h_cur_c
        n, _, l_cur = dw_c.shape
        d = h_cur_c.shape[1]
        out_q = h_cur_c.new_empty((n, d))
        out_k = h_cur_c.new_empty((n, d))
        out_v = h_cur_c.new_empty((n, d))
        out_r = h_cur_c.new_empty((n, d))
        rstd = torch.empty((4 if use_postnorm else 3, n), device=h_cur_c.device, dtype=torch.float32)
        xhat3 = h_cur_c.new_empty((n, d)) if use_postnorm else out_r
        block_d = triton.next_power_of_2(d)
        _mudd_step_fwd_4_kernel[(n,)](
            h_buf, h_cur_c, dw_c, gamma_c, out_q, out_k, out_v, out_r, xhat3, rstd,
            n, d, _RMS_EPS, _POSTNORM_EPS, l_cur, block_d,
            POSTNORM=use_postnorm, PERSIST=persist, num_warps=_fwd_warps(block_d),
        )
        saved_h = h_buf[0] if persist else h_cur_c
        if use_postnorm:
            ctx.save_for_backward(dw_c, out_q, out_k, out_v, xhat3, rstd, gamma_c, h_buf, saved_h)
        else:
            ctx.save_for_backward(dw_c, out_q, out_k, out_v, rstd, h_buf, saved_h)
        ctx.grad_h_buf = grad_h_buf
        ctx.use_postnorm = use_postnorm
        ctx.is_last = is_last
        ctx.persist = persist
        return out_q, out_k, out_v, out_r

    @staticmethod
    @once_differentiable
    def backward(ctx, d_q, d_k, d_v, d_r):
        d_q_c = d_q.contiguous()
        d_k_c = d_k.contiguous()
        d_v_c = d_v.contiguous()
        d_r_c = d_r.contiguous()
        if ctx.use_postnorm:
            dw_c, out_q, out_k, out_v, xhat3, rstd, gamma_c, h_buf, h_cur_saved = ctx.saved_tensors
            d_gamma = _compute_postnorm_dgamma(d_r_c, xhat3, gamma_c.dtype)
        else:
            dw_c, out_q, out_k, out_v, rstd, h_buf, h_cur_saved = ctx.saved_tensors
            xhat3 = gamma_c = d_r_c
            d_gamma = None
        n, _, l_cur = dw_c.shape
        d = h_buf.shape[2]
        ddw = torch.empty((n, 4, l_cur), device=dw_c.device, dtype=torch.float32)
        dh_cur = h_buf.new_empty((n, d))
        if d > 512 and d % 512 == 0:
            _mudd_step_bwd_4_strip_kernel[(n,)](
                d_q_c, d_k_c, d_v_c, d_r_c, out_q, out_k, out_v, xhat3, rstd, gamma_c,
                dw_c, h_buf, h_cur_saved, ctx.grad_h_buf, ddw, dh_cur,
                n, d, l_cur, 512, d // 512,
                POSTNORM=ctx.use_postnorm, IS_LAST=ctx.is_last, PERSIST=ctx.persist,
                num_warps=1,
            )
        else:
            block_d = triton.next_power_of_2(d)
            _mudd_step_bwd_4_kernel[(n,)](
                d_q_c, d_k_c, d_v_c, d_r_c, out_q, out_k, out_v, xhat3, rstd, gamma_c,
                dw_c, h_buf, h_cur_saved, ctx.grad_h_buf, ddw, dh_cur,
                n, d, l_cur, block_d,
                POSTNORM=ctx.use_postnorm, IS_LAST=ctx.is_last, PERSIST=ctx.persist,
                num_warps=_bwd_warps(block_d),
            )
        if ddw.dtype != dw_c.dtype:
            ddw = ddw.to(dw_c.dtype)
        return dh_cur, ddw, d_gamma, None, None, None, None


class _StepChain1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h_cur, dw, post_gamma, h_buf, grad_h_buf, is_last, persist):
        h_cur_c = h_cur.contiguous()
        dw_c = dw.contiguous()
        use_postnorm = post_gamma is not None
        gamma_c = post_gamma.contiguous() if use_postnorm else h_cur_c
        n, _, l_cur = dw_c.shape
        d = h_cur_c.shape[1]
        out = h_cur_c.new_empty((n, d))
        rstd = torch.empty((n,), device=h_cur_c.device, dtype=torch.float32) if use_postnorm else out
        xhat0 = h_cur_c.new_empty((n, d)) if use_postnorm else out
        block_d = triton.next_power_of_2(d)
        _mudd_step_fwd_1_kernel[(n,)](
            h_buf, h_cur_c, dw_c, gamma_c, out, xhat0, rstd,
            n, d, _POSTNORM_EPS, l_cur, block_d,
            POSTNORM=use_postnorm, PERSIST=persist, num_warps=_fwd_warps(block_d),
        )
        saved_h = h_buf[0] if persist else h_cur_c
        if use_postnorm:
            ctx.save_for_backward(dw_c, xhat0, rstd, gamma_c, h_buf, saved_h)
        else:
            ctx.save_for_backward(dw_c, h_buf, saved_h)
        ctx.grad_h_buf = grad_h_buf
        ctx.use_postnorm = use_postnorm
        ctx.is_last = is_last
        ctx.persist = persist
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        dout_c = dout.contiguous()
        if ctx.use_postnorm:
            dw_c, xhat0, rstd, gamma_c, h_buf, h_cur_saved = ctx.saved_tensors
            d_gamma = _compute_postnorm_dgamma(dout_c, xhat0, gamma_c.dtype)
        else:
            dw_c, h_buf, h_cur_saved = ctx.saved_tensors
            xhat0 = rstd = gamma_c = dout_c
            d_gamma = None
        n, _, l_cur = dw_c.shape
        d = h_buf.shape[2]
        ddw = torch.empty((n, 1, l_cur), device=dw_c.device, dtype=torch.float32)
        dh_cur = h_buf.new_empty((n, d))
        block_d = triton.next_power_of_2(d)
        _mudd_step_bwd_1_kernel[(n,)](
            dout_c, xhat0, rstd, gamma_c, dw_c, h_buf, h_cur_saved,
            ctx.grad_h_buf, ddw, dh_cur,
            n, d, l_cur, block_d,
            POSTNORM=ctx.use_postnorm, IS_LAST=ctx.is_last, PERSIST=ctx.persist,
            num_warps=_bwd_warps(block_d),
        )
        if ddw.dtype != dw_c.dtype:
            ddw = ddw.to(dw_c.dtype)
        return dh_cur, ddw, d_gamma, None, None, None, None


def mudd_init_chain(x0_flat: torch.Tensor, num_slots: int):
    """Allocate contiguous forward/backward depth buffers and persist X_0 into slot 0."""
    n, d = x0_flat.shape
    h_buf = x0_flat.new_empty((num_slots, n, d))
    if torch.is_grad_enabled() and x0_flat.requires_grad:
        grad_h_buf = x0_flat.new_empty((num_slots, n, d))
        x_b0 = _InitSlot.apply(x0_flat.contiguous(), h_buf, grad_h_buf)
    else:
        grad_h_buf = x0_flat.new_empty((0,))
        h_buf[0].copy_(x0_flat)
        x_b0 = x0_flat
    return x_b0, h_buf, grad_h_buf


def mudd_step_norm_chain(h_cur: torch.Tensor, dw: torch.Tensor, post_gamma, h_buf: torch.Tensor,
                         grad_h_buf: torch.Tensor, *, is_last: bool, persist: bool):
    """4-way DA step returning `(hq, hk, hv, xr)` (each `[N, D]`) with fused Q/K/V RMSNorm and optional Post-DA Norm."""
    return _StepNormChain.apply(h_cur, dw, post_gamma, h_buf, grad_h_buf, is_last, persist)


def mudd_step_chain(h_cur: torch.Tensor, dw: torch.Tensor, post_gamma, h_buf: torch.Tensor,
                    grad_h_buf: torch.Tensor, *, is_last: bool, persist: bool):
    """1-way terminal DA step returning `[N, D]` with optional Post-DA Norm."""
    return _StepChain1.apply(h_cur, dw, post_gamma, h_buf, grad_h_buf, is_last, persist)
