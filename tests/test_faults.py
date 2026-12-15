# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carmen Lok
"""CPU checks of the fault injection and restore on a toy MoE-shaped module."""

import pytest

torch = pytest.importorskip("torch")

from fault_gate import make_fault, restore_fault  # noqa: E402

N_LAYERS, N_EXPERTS, HIDDEN = 3, 64, 32


class Experts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w2_weight_scale = torch.nn.Parameter(
            torch.rand(N_EXPERTS) + 0.5, requires_grad=False
        )


class Mlp(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = torch.nn.Linear(HIDDEN, N_EXPERTS, bias=False)
        self.experts = Experts()


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = Mlp()


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.layers = torch.nn.ModuleList(Layer() for _ in range(N_LAYERS))


def _snapshot(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def _assert_restored(model, before):
    n, same = restore_fault(model)
    assert same and n > 0
    for name, p in model.named_parameters():
        assert torch.equal(p, before[name]), name


@pytest.mark.parametrize("factor", [0.01, 0.05, 0.2])
def test_scale_multiplies_every_expert_scale(factor):
    m = Toy()
    before = _snapshot(m)
    hits = make_fault("scale", factor)(m)
    assert hits == N_LAYERS * N_EXPERTS
    for layer, ref in zip(m.layers, (before[f"layers.{i}.mlp.experts.w2_weight_scale"]
                                     for i in range(N_LAYERS))):
        torch.testing.assert_close(layer.mlp.experts.w2_weight_scale, ref * (1 + factor))
    _assert_restored(m, before)


@pytest.mark.parametrize("n_drop", [1, 4, 16])
def test_drop_zeroes_n_experts_per_layer(n_drop):
    m = Toy()
    before = _snapshot(m)
    hits = make_fault("drop", n_drop)(m)
    assert hits == N_LAYERS * n_drop
    for layer in m.layers:
        assert int((layer.mlp.experts.w2_weight_scale == 0).sum()) == n_drop
    # Router weights are untouched by a drop fault.
    for i, layer in enumerate(m.layers):
        assert torch.equal(layer.mlp.gate.weight, before[f"layers.{i}.mlp.gate.weight"])
    _assert_restored(m, before)


@pytest.mark.parametrize("strength", [0.02, 0.1, 0.5])
def test_router_noise_scales_with_weight_std(strength):
    m = Toy()
    before = _snapshot(m)
    hits = make_fault("router", strength)(m)
    assert hits == N_LAYERS
    for i, layer in enumerate(m.layers):
        w0 = before[f"layers.{i}.mlp.gate.weight"]
        noise = layer.mlp.gate.weight - w0
        ratio = float(noise.detach().std() / w0.detach().std())
        assert abs(ratio - strength) < 0.1 * strength
    _assert_restored(m, before)


def test_fault_is_deterministic():
    a, b = Toy(), Toy()
    make_fault("drop", 4)(a)
    make_fault("drop", 4)(b)
    for (_, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
        assert torch.equal(pa, pb)


def test_second_fault_without_restore_is_refused():
    m = Toy()
    make_fault("scale", 0.05)(m)
    with pytest.raises(RuntimeError):
        make_fault("scale", 0.05)(m)


def test_unknown_fault_kind():
    with pytest.raises(ValueError):
        make_fault("bias", 0.1)
