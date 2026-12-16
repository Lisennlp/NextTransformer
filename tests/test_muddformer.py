"""MUDDFormer plugin: step-0 equivalence, multiway dense aggregation, causality, optimizer ownership, and audit."""
from dataclasses import replace

import pytest
import torch

from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model
from nexttransformer.protocol.compute import audit_graph
from nexttransformer.training.optimizer import parameter_groups


def build(layers=3, seed=1, perturb=False, **options):
    c = debug_config("muddformer")
    c = replace(c, layers=layers, options=dict(c.options, **options))
    model = build_model(c, "cpu", seed=seed)
    if perturb:
        generator = torch.Generator().manual_seed(seed + 100)
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(0.15 * torch.randn(p.shape, generator=generator, dtype=p.dtype))
    return model


@pytest.mark.parametrize("mudd_postnorm", [True, False])
def test_step_zero_matches_residual_standard(mudd_postnorm):
    c_mudd = replace(
        debug_config("muddformer"),
        layers=3,
        options=dict(debug_config("muddformer").options, mudd_postnorm=mudd_postnorm),
    )
    c_std = replace(debug_config("residual_standard"), layers=3)
    mudd = build_model(c_mudd, "cpu", seed=7).eval()
    std = build_model(c_std, "cpu", seed=7).eval()
    std_state = std.state_dict()
    mudd_state = mudd.state_dict()
    for name, tensor in std_state.items():
        if name in mudd_state:
            mudd_state[name].copy_(tensor)
    idx = torch.randint(c_mudd.vocab_size, (2, c_mudd.sequence_len), generator=torch.Generator().manual_seed(11))
    with torch.no_grad():
        logits_mudd = mudd(idx)
        logits_std = std(idx)
    torch.testing.assert_close(logits_mudd, logits_std, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mudd_postnorm", [True, False])
def test_initial_weights_are_identity_prior(mudd_postnorm):
    model = build(layers=4, perturb=False, mudd_postnorm=mudd_postnorm)
    for layer, da in enumerate(model.residual_maps):
        expected_ways = 4 if layer < 3 else 1
        assert da.ways == expected_ways and da.num_sources == layer + 2
        assert torch.count_nonzero(da.w2) == 0
        expected_static = torch.zeros(expected_ways, layer + 2)
        if not mudd_postnorm:
            expected_static[:, -1] = 1.0
            assert da.post_norm_weight is None
        else:
            torch.testing.assert_close(da.post_norm_weight, torch.full((model.config.width,), 1e-3))
        torch.testing.assert_close(da.static, expected_static, rtol=0, atol=0)
        sources = [torch.randn(2, 5, model.config.width) for _ in range(layer + 2)]
        outs = da(sources)
        assert len(outs) == expected_ways
        for out in outs:
            torch.testing.assert_close(out, sources[-1], rtol=0, atol=0)


@pytest.mark.parametrize("mudd_postnorm", [True, False])
def test_causal_and_every_parameter_receives_gradients(mudd_postnorm):
    model = build(layers=3, perturb=True, mudd_postnorm=mudd_postnorm).train()
    model.set_training_stage(0)
    c = model.config
    idx = torch.randint(c.vocab_size, (2, c.sequence_len), generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        before = model(idx)
        changed = idx.clone()
        changed[:, -1] = (changed[:, -1] + 1) % c.vocab_size
        after = model(changed)
    torch.testing.assert_close(before[:, :-1], after[:, :-1])

    loss = model(idx, idx)
    loss.backward()
    assert torch.isfinite(loss)
    missing = [name for name, p in model.named_parameters() if p.requires_grad and (p.grad is None or not p.grad.any())]
    assert not missing
    frozen = {name for name, p in model.named_parameters() if not p.requires_grad}
    assert frozen == {"resid_lambdas", "x0_lambdas", "backout_lambda"}


@pytest.mark.parametrize("mudd_postnorm", [True, False])
def test_da_parameters_belong_to_adamw_without_decay(mudd_postnorm):
    model = build(layers=3, perturb=False, mudd_postnorm=mudd_postnorm)
    model.set_training_stage(0)
    owners = {name: group for group in parameter_groups(model) for name in group["parameter_names"]}
    da_names = [name for name in owners if name.startswith("residual_maps.")]
    assert len(da_names) == (4 if mudd_postnorm else 3) * 3
    assert all(owners[name]["kind"] == "adamw" and owners[name]["weight_decay"] == 0 for name in da_names)


@pytest.mark.parametrize("mudd_postnorm", [True, False])
def test_cost_audit_has_no_unknown_operators(mudd_postnorm):
    base = debug_config("muddformer")
    c = replace(base, layers=3, options=dict(base.options, mudd_postnorm=mudd_postnorm))
    report = audit_graph(c, sequence_len=c.sequence_len, batch=2, stage="joint")
    assert not report["unknown"], f"uncovered operators: {report['unknown']}"
    assert report["total"] > 0


@pytest.mark.parametrize("ve_gate_source", ["v", "r"])
def test_ve_gate_source_options_work(ve_gate_source):
    model = build(layers=2, perturb=True, ve_gate_source=ve_gate_source).train()
    idx = torch.randint(model.config.vocab_size, (2, model.config.sequence_len))
    loss = model(idx, idx)
    loss.backward()
    assert torch.isfinite(loss)


def test_expand_last_and_round64_shapes():
    model = build(layers=4, perturb=False, expand_last=True, round64=True)
    # layers 0..2: ways=4, num_sources=2,3,4 -> out_dim=8,12,16 -> round64 -> hid_dim=64
    for layer in range(3):
        da = model.residual_maps[layer]
        out_dim = 4 * (layer + 2)
        assert da.w1.shape == (model.config.width, 64)
        assert da.w2.shape == (64, out_dim)
    # layer 3 (last): ways=1, num_sources=5 -> expand_last -> 20 -> round64 -> 64
    da_last = model.residual_maps[3]
    assert da_last.w1.shape == (model.config.width, 64)
    assert da_last.w2.shape == (64, 5)
    # At formal depth (L=23), last layer has num_sources=24 -> expand_last=96 -> round64=128
    model_deep = build(layers=23, perturb=False, expand_last=True, round64=True)
    assert model_deep.residual_maps[-1].w1.shape == (model_deep.config.width, 128)
    assert model_deep.residual_maps[-1].w2.shape == (128, 24)


def test_invalid_options_rejected():
    c = debug_config("muddformer")
    with pytest.raises(ValueError, match="ve_gate_source"):
        replace(c, options=dict(c.options, ve_gate_source="q"))
    with pytest.raises(ValueError, match="mudd_postnorm"):
        replace(c, options=dict(c.options, mudd_postnorm="yes"))
    with pytest.raises(ValueError, match="window_pattern"):
        replace(c, window_pattern="SSSL")
