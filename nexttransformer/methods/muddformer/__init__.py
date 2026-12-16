"""MUDDFormer: Multiway Dynamic Dense Connections (Xiao et al., ICML 2025, arXiv:2502.12170).

After each Transformer block i (1-indexed, i = 1..L), Depth-wise Aggregate (DA) modules dynamically
combine all preceding block outputs X_{:i} = {X_0, ..., X_i} into four decoupled input streams
(Query, Key, Value, Residual) for block i + 1, and a single Residual stream before the final LM head:

    A_i^(s)(X_i) = GELU(RMSNorm(X_i) W_1^(s)) W_2^(s) + a_i^(s),   s in {Q, K, V, R}
    agg_i^(s)    = sum_{j=0}^{i} A_{i,j}^(s) * X_j

With the official PyTorch pretraining recipe (`mudd_postnorm=True`, matching
`Caiyun-AI/MUDDFormer/pytorch/configs/muddformer_xl.yml`), each DA output adds the current block output
as an explicit identity residual skip, with a learnable Post-DA RMSNorm (`weight` initialized to `1e-3`)
on the Residual stream (`s = R`, and the single terminal stream) and `a_i` initialized to `0`:

    X_bar_i^(s) = X_i + agg_i^(s)                     for s in {Q, K, V}
    X_bar_i^R   = X_i + PostDANorm_i(agg_i^R)

When `mudd_postnorm=False`, `a_{i,i} = 1` (0 elsewhere) and `X_bar_i^(s) = agg_i^(s)` (Paper Eqs. 5-8).
In both settings, initialization (`W_1 ~ N(0, 1/D)`, `W_2 = 0`) gives exact Pre-Norm Transformer
(`residual_standard`) equivalence at step 0.

Block i + 1 consumes the four decoupled streams:

    X_A = MHA(norm(X_bar_i^Q), norm(X_bar_i^K), norm(X_bar_i^V)) + X_bar_i^R
    X_{i+1} = X_A + MLP(norm(X_A))

Implementation notes:
- All DA modules (including `post_norm_weight` when `mudd_postnorm=True`) live under `self.residual_maps`,
  so `nexttransformer/training/optimizer.py` routes them to auxiliary AdamW (`weight_decay = 0`).
- Connection coefficients and depth aggregation accumulate in FP32 (`coefficient_precision`), and the
  tanh-approximation GELU and weighted Post-DA RMSNorm use only operators registered in
  `reference-aten-math-v2`.
- On CUDA BF16, `_ordinary_hidden` uses the official contiguous-buffer SSA Triton chain with fused
  Q/K/V RMSNorm and Post-DA Norm (`kernels.py`), while CPU and FakeTensor cost audits execute the pure
  ATen reference.
- The shared full-attention shell keeps Smear, Value Embeddings (with `ve_gate` conditioned on
  `norm(x_v)` by default, configurable via `ve_gate_source`), RoPE, QK-Norm * 1.2, ReLU^2 MLP,
  and logit softcap, while freezing `resid_lambdas`, `x0_lambdas`, and `backout_lambda`.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

from nanochat.flash_attention import flash_attn
from nexttransformer.models.backbone import apply_rotary_emb, norm
from nexttransformer.models.lm import ReferenceLM
from nexttransformer.models.residual import coefficient_precision

_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_POSTNORM_EPS = 1e-6


def _cuda_kernel_supported(value, width):
    # Keep CPU, FakeTensor cost audits, and non-BF16 execution on the pure ATen reference.
    return type(value) is torch.Tensor and value.is_cuda and value.dtype == torch.bfloat16 and width <= 4096


def gelu_tanh(x):
    """Tanh-approximation GELU using only operators registered in reference-aten-math-v2."""
    return 0.5 * x * (1.0 + torch.tanh(_SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)))


def _post_rms_norm(x, weight):
    """Weighted RMSNorm (eps=1e-6) using only operators registered in reference-aten-math-v2."""
    xf = coefficient_precision(x)
    rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + _POSTNORM_EPS)
    return (xf * rstd).to(weight.dtype) * weight


class DepthwiseAggregate(nn.Module):
    """Multiway dynamic dense aggregation across all `num_sources` preceding layer outputs."""

    def __init__(self, width, num_sources, ways, mudd_postnorm=True, last_layer=False, expand_last=True, round64=True):
        super().__init__()
        self.width = width
        self.num_sources = num_sources
        self.ways = ways
        self.mudd_postnorm = bool(mudd_postnorm)
        out_dim = ways * num_sources
        hid_dim = out_dim * 4 if (last_layer and expand_last) else out_dim
        if round64:
            hid_dim = (hid_dim // 64 + 1) * 64
        self.hid_dim = hid_dim
        self.w1 = nn.Parameter(torch.empty(width, hid_dim))
        self.w2 = nn.Parameter(torch.empty(hid_dim, out_dim))
        self.static = nn.Parameter(torch.empty(ways, num_sources))
        if self.mudd_postnorm:
            self.post_norm_weight = nn.Parameter(torch.empty(width))
        else:
            self.register_parameter("post_norm_weight", None)

    @torch.no_grad()
    def reset_parameters(self):
        """Official Caiyun-AI/MUDDFormer init: W1 ~ N(0, 1/D), W2 = 0, static/post_norm identity prior."""
        nn.init.normal_(self.w1, mean=0.0, std=self.width ** -0.5)
        nn.init.zeros_(self.w2)
        self.static.zero_()
        if self.mudd_postnorm:
            self.post_norm_weight.fill_(1e-3)
        else:
            self.static[:, -1] = 1.0

    def weights(self, x):
        """Position-wise dense connection weights [..., ways, num_sources] in coefficient precision."""
        pre = norm(x) @ self.w1.to(x.dtype)
        h = F.gelu(pre, approximate="tanh") if (type(pre) is torch.Tensor and pre.is_cuda) else gelu_tanh(pre)
        dyn = coefficient_precision(h @ self.w2.to(h.dtype)).unflatten(-1, (self.ways, self.num_sources))
        return dyn + self.static.to(dyn.dtype)

    def forward(self, sources):
        """Aggregate `sources` (length `num_sources`, each [B, T, D]) into `ways` output tensors."""
        y_res = sources[-1]
        out_dtype = y_res.dtype
        w = self.weights(y_res)
        # Combine one source at a time in FP32 so autograd stores references rather than stacked copies.
        outputs = []
        for c in range(self.ways):
            wc = w[:, :, c]
            acc = wc[..., 0:1] * sources[0].to(w.dtype)
            for j in range(1, self.num_sources):
                acc = acc + wc[..., j:j + 1] * sources[j].to(w.dtype)
            if self.mudd_postnorm:
                if c == self.ways - 1:
                    outputs.append((y_res.to(w.dtype) + _post_rms_norm(acc, self.post_norm_weight.to(w.dtype))).to(out_dtype))
                else:
                    outputs.append((y_res.to(w.dtype) + acc).to(out_dtype))
            else:
                outputs.append(acc.to(out_dtype))
        return outputs


class MUDDFormer(ReferenceLM):
    """Full-attention shared shell with block-level Multiway Dynamic Dense Connections."""

    def __init__(self, config):
        super().__init__(config)
        self.ve_gate_source = config.option("ve_gate_source")
        self.mudd_postnorm = config.option("mudd_postnorm")
        expand_last = config.option("expand_last")
        round64 = config.option("round64")
        self.residual_maps = nn.ModuleList(
            DepthwiseAggregate(
                config.width,
                layer + 2,
                4 if layer < config.n_layer - 1 else 1,
                mudd_postnorm=self.mudd_postnorm,
                last_layer=(layer == config.n_layer - 1),
                expand_last=expand_last,
                round64=round64,
            )
            for layer in range(config.n_layer)
        )

    def _attention_prenormed(self, hq, hk, hv, x_r, idx, physical):
        """Multi-input attention taking already RMS-normalized `(hq, hk, hv)` and unnormalized `x_r`."""
        c = self.config
        b, t = idx.shape
        attn = self.transformer.h[physical].attn
        q = attn.c_q(hq).view(b, t, attn.n_head, attn.head_dim)
        k = attn.c_k(hk).view(b, t, attn.n_kv_head, attn.head_dim)
        v = attn.c_v(hv).view(b, t, attn.n_kv_head, attn.head_dim)
        ve = self.value_embeds[str(physical)](idx).to(hv.dtype) if str(physical) in self.value_embeds else None
        if ve is not None:
            ve = ve.view(b, t, attn.n_kv_head, attn.head_dim)
            gate_in = hv if self.ve_gate_source == "v" else norm(x_r)
            gate = 3 * torch.sigmoid(attn.ve_gate(gate_in[..., :attn.ve_gate_channels]))
            v = v + gate.unsqueeze(-1) * ve
        cos, sin = self.cos[:, :t], self.sin[:, :t]
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q) * 1.2, norm(k) * 1.2
        window = self._window(physical, c.n_layer)
        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window)
        out = attn.c_proj(y.contiguous().view(b, t, attn.n_embd))
        self._record("block", physical=physical, virtual=physical, window=window[0], tokens=idx.numel(),
                     sequence_len=t, ve=ve is not None, mixer="softmax", residual=c.method)
        return out

    def _attention_prenormed_cuda(self, hq, hk, hv, x_r, idx, physical):
        """CUDA multi-input attention using bit-exact fused RopeNormScale and ValueResidual."""
        from .kernels import fast_rope_norm_scale, fast_value_residual

        c = self.config
        b, t = idx.shape
        attn = self.transformer.h[physical].attn
        q = attn.c_q(hq).view(b, t, attn.n_head, attn.head_dim)
        k = attn.c_k(hk).view(b, t, attn.n_kv_head, attn.head_dim)
        v = attn.c_v(hv).view(b, t, attn.n_kv_head, attn.head_dim)
        ve = self.value_embeds[str(physical)](idx).to(hv.dtype) if str(physical) in self.value_embeds else None
        if ve is not None:
            ve = ve.view(b, t, attn.n_kv_head, attn.head_dim)
            gate_in = hv if self.ve_gate_source == "v" else norm(x_r)
            gate = 3 * torch.sigmoid(attn.ve_gate(gate_in[..., :attn.ve_gate_channels]))
            v = fast_value_residual(v, gate, ve)
        cos, sin = self.cos[:, :t], self.sin[:, :t]
        q = fast_rope_norm_scale(q, cos, sin)
        k = fast_rope_norm_scale(k, cos, sin)
        window = self._window(physical, c.n_layer)
        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window)
        out = attn.c_proj(y.contiguous().view(b, t, attn.n_embd))
        self._record("block", physical=physical, virtual=physical, window=window[0], tokens=idx.numel(),
                     sequence_len=t, ve=ve is not None, mixer="softmax", residual=c.method)
        return out

    def _attention_multiway(self, x_q, x_k, x_v, x_r, idx, physical):
        """Pre-norm multi-input attention matching CausalSelfAttention when x_q == x_k == x_v == x_r."""
        return self._attention_prenormed(norm(x_q), norm(x_k), norm(x_v), x_r, idx, physical)

    def _ordinary_hidden_cuda(self, idx, x0):
        from .kernels import fast_add_norm, mudd_init_chain, mudd_step_chain, mudd_step_norm_chain

        c = self.config
        b, t, d = x0.shape
        x_b0, h_buf, grad_h_buf = mudd_init_chain(x0.reshape(b * t, d), c.n_layer)
        x_r = x_b0.view(b, t, d)
        hq = hk = hv = None
        for i in range(c.n_layer):
            if hq is None:
                h = norm(x_r)
                attn_out = self._attention_prenormed_cuda(h, h, h, x_r, idx, i)
            else:
                attn_out = self._attention_prenormed_cuda(hq, hk, hv, x_r, idx, i)
            x_a, x_a_norm = fast_add_norm(x_r, attn_out)
            x_out = x_a + self.transformer.h[i].mlp(x_a_norm)
            h_cur = x_out.reshape(b * t, d)
            da = self.residual_maps[i]
            dw = da.weights(h_cur)
            post_gamma = da.post_norm_weight
            is_last = i == c.n_layer - 1
            if not is_last:
                hq_f, hk_f, hv_f, x_r_f = mudd_step_norm_chain(
                    h_cur, dw, post_gamma, h_buf, grad_h_buf, is_last=False, persist=True
                )
                hq, hk, hv, x_r = hq_f.view(b, t, d), hk_f.view(b, t, d), hv_f.view(b, t, d), x_r_f.view(b, t, d)
                self._record("depth_read", layer=i, sources=i + 2, ways=4, tokens=idx.numel())
            else:
                out_flat = mudd_step_chain(
                    h_cur, dw, post_gamma, h_buf, grad_h_buf, is_last=True, persist=False
                )
                x_r = out_flat.view(b, t, d)
                self._record("depth_read", layer=i, sources=i + 2, ways=1, tokens=idx.numel())
        return x_r, None

    def _ordinary_hidden(self, idx):
        c = self.config
        x0 = self._embed_reference(idx)
        if _cuda_kernel_supported(x0, c.width):
            return self._ordinary_hidden_cuda(idx, x0)
        sources = [x0]
        x_q = x_k = x_v = x_r = x0
        for i in range(c.n_layer):
            x_a = x_r + self._attention_multiway(x_q, x_k, x_v, x_r, idx, i)
            x_out = x_a + self.transformer.h[i].mlp(norm(x_a))
            sources.append(x_out)
            mixed = self.residual_maps[i](sources)
            self._record("depth_read", layer=i, sources=len(sources), ways=len(mixed), tokens=idx.numel())
            if i < c.n_layer - 1:
                x_q, x_k, x_v, x_r = mixed
            else:
                (x_r,) = mixed
        return x_r, None


model = MUDDFormer
frozen = ("resid_lambdas", "x0_lambdas", "backout_lambda")


def check(config):
    if config.window_pattern != "L":
        raise ValueError("MUDDFormer retains full causal attention in every layer (window_pattern L)")
    source = config.option("ve_gate_source")
    if source not in ("v", "r"):
        raise ValueError("ve_gate_source must be 'v' or 'r'")
    for flag in ("mudd_postnorm", "expand_last", "round64"):
        if not isinstance(config.option(flag), bool):
            raise ValueError(f"{flag} must be a boolean")
