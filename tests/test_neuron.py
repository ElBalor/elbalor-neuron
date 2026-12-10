"""Tests for the neuron front end and the gradient reserve.

E1  ALSGate masks magnitude only — every channel argument is untouched
E2  ALSGate gradient flows through the surrogate, and the threshold adapts
E3  ElbalorNeuron forward shapes, describe() keys, and eval is read-only
E4  GradientReserve keeps a vector, not a norm: direction survives, sign is kept
E5  release_into writes C_do and empties the reserve; phase_mem is untouched
E6  state_dict round-trip

Run:  python tests/test_neuron.py        (or pytest tests/)
"""

import torch

import elbalor
from elbalor import (ALSGate, ElbalorNeuron, GradientReserve, ArchD_STDP_Linear)

torch.manual_seed(0)
DEV = "cpu"          # ArchD is CPU-cheap at these widths; keeps the test quick


# ── E1 / E2 ───────────────────────────────────────────────────────────
def test_e1_als_gate_preserves_phase():
    gate = ALSGate(16).to(DEV).eval()
    z = torch.complex(torch.randn(4, 16), torch.randn(4, 16))
    out, s = gate(z)
    assert out.shape == z.shape and s.shape == z.shape
    assert torch.allclose(out.angle(), z.angle(), atol=1e-5), \
        "the gate rotated a channel"
    # Magnitude is scaled by between leak and 1, never zeroed.
    ratio = out.abs() / z.abs().clamp_min(1e-8)
    assert float(ratio.min()) >= gate.leak - 1e-6
    assert float(ratio.max()) <= 1.0 + 1e-6
    assert bool((s == 0).any()), "nothing ever leaks; the gate is dead"


def test_e2_als_gate_gradient_and_adaptation():
    gate = ALSGate(8, threshold=0.6, target_rate=0.15).to(DEV)
    gate.train()
    zr = (torch.randn(64, 8) * 3.0).requires_grad_(True)
    zi = (torch.randn(64, 8) * 3.0).requires_grad_(True)
    out, _ = gate(torch.complex(zr, zi))
    out.abs().sum().backward()
    assert zr.grad is not None and torch.isfinite(zr.grad).all()
    assert float(zr.grad.abs().sum()) > 0, "surrogate blocked the gradient"

    before = gate.threshold.detach().clone()
    for _ in range(50):
        gate(torch.complex(torch.randn(64, 8) * 3.0, torch.randn(64, 8) * 3.0))
    assert not torch.allclose(before, gate.threshold.detach()), \
        "threshold never adapted"


# ── E3 ────────────────────────────────────────────────────────────────
def test_e3_elbalor_neuron():
    neuron = ElbalorNeuron(8, inference_learning=False).to(DEV)
    neuron.eval()
    x = torch.randn(2, 3, 8, device=DEV)
    w0 = neuron.core.weight.detach().clone()
    with torch.no_grad():
        out = neuron(x)
    assert out.shape == x.shape and torch.isfinite(out).all()
    assert torch.equal(neuron.core.weight, w0), "base weight moved in eval"

    desc = neuron.describe()
    for key in ("neuron", "rungs", "activation", "gate", "spike_rate"):
        assert key in desc
    assert desc["rungs"] == [1, 2, 3]
    assert set(neuron.rung_weights()) == {"C_obs", "C_do", "C_struct"}


# ── E4 ────────────────────────────────────────────────────────────────
def test_e4_reserve_keeps_direction_not_norm():
    res = GradientReserve(16, 4, phi=0.0)
    g1 = torch.randn(8, 16)
    res.accumulate(g1, p=torch.zeros(16))
    d1 = res.direction()
    assert abs(float(d1.norm()) - 1.0) < 1e-5, "direction is not normalised"

    # Scaling the refusal must not change the direction at all.
    res2 = GradientReserve(16, 4, phi=0.0)
    res2.accumulate(g1 * 1000.0, p=torch.zeros(16))
    assert torch.allclose(res2.direction(), d1, atol=1e-5), \
        "direction depended on magnitude"

    # Reversing it must reverse the direction — a magnitude channel cannot do
    # this, which is the whole point.
    res3 = GradientReserve(16, 4, phi=0.0)
    res3.accumulate(-g1, p=torch.zeros(16))
    assert torch.allclose(res3.direction(), -d1, atol=1e-5)

    # And the released matrix is odd in the direction, so the sign survives.
    a, b = res.delta_C(), res3.delta_C()
    assert a.shape == (4, 4) and torch.isfinite(a).all()
    assert torch.allclose(a, -b, atol=1e-6), "release lost the sign"
    assert torch.allclose(a, a.t(), atol=1e-6), "update is not symmetric"

    # Permeability gates what is kept: p=1 accepts everything, so nothing lands.
    res4 = GradientReserve(16, 4, phi=0.0)
    res4.accumulate(g1, p=torch.ones(16))
    assert float(res4.vector.abs().sum()) < 1e-8


def test_e4b_reserve_decays_but_keeps_axis():
    res = GradientReserve(16, 4, phi=0.9)
    g = torch.randn(8, 16)
    res.accumulate(g, p=torch.zeros(16))
    v1 = res.direction()
    n1 = float(res.vector.norm())

    # Energy bleeds off under decay...
    for _ in range(5):
        res.accumulate(torch.zeros_like(g), p=torch.ones(16))
    assert float(res.vector.norm()) < n1
    # ...but the axis it was refused along does not move while it lasts.
    assert torch.allclose(res.direction(), v1, atol=1e-6), \
        "decay smeared the direction"

    # Given enough decay it does die, and then reports no direction at all.
    for _ in range(400):
        res.accumulate(torch.zeros_like(g), p=torch.ones(16))
    assert float(res.vector.norm()) < 1e-6
    assert torch.allclose(res.direction(), torch.zeros(16), atol=1e-12)


# ── E5 / E6 ───────────────────────────────────────────────────────────
def test_e5_release_into_C_do():
    layer = ArchD_STDP_Linear(8, 8, num_tasks=None, task_bias_mode="none")
    layer.train()
    res = GradientReserve.from_layer(layer)
    assert res.small_dim == layer.C_do_real.shape[0]

    res.accumulate(torch.randn(4, 8), p=torch.zeros(8))
    c_do0 = layer.C_do_real.detach().clone()
    phase0 = layer.phase_mem.detach().clone()

    assert res.release_into(layer) is True
    assert not torch.allclose(layer.C_do_real.detach(), c_do0), \
        "C_do was not written"
    assert torch.equal(layer.phase_mem, phase0), \
        "the reserve touched phase_mem; those states must stay separate"
    assert float(res.vector.abs().sum()) == 0.0, "reserve was not emptied"

    # A layer without an interventional matrix is left alone, not crashed on.
    class _Plain(torch.nn.Module):
        pass

    res.accumulate(torch.randn(4, 8), p=torch.zeros(8))
    assert res.release_into(_Plain()) is False


def test_e6_reserve_state_dict():
    res = GradientReserve(8, 2, phi=0.5)
    res.accumulate(torch.randn(3, 8), p=torch.zeros(8))
    sd = res.state_dict()
    other = GradientReserve(8, 2, phi=0.5)
    other.load_state_dict(sd)
    assert torch.allclose(other.vector, res.vector)
    assert torch.allclose(other.mass, res.mass)
    assert torch.allclose(other.delta_C(), res.delta_C())
    assert "GradientReserve" in repr(res)


TESTS = [test_e1_als_gate_preserves_phase,
         test_e2_als_gate_gradient_and_adaptation,
         test_e3_elbalor_neuron,
         test_e4_reserve_keeps_direction_not_norm,
         test_e4b_reserve_decays_but_keeps_axis,
         test_e5_release_into_C_do,
         test_e6_reserve_state_dict]


if __name__ == "__main__":
    print("=" * 66)
    print(f"ELBALOR — NEURON + GRADIENT RESERVE  (v{elbalor.__version__})")
    print("=" * 66)
    n_pass = 0
    for t in TESTS:
        try:
            t()
            print(f"  [PASS] {t.__name__}")
            n_pass += 1
        except AssertionError as e:
            print(f"  [FAIL] {t.__name__} — {e}")
    print(f"\n{n_pass}/{len(TESTS)} PASSED")
    raise SystemExit(0 if n_pass == len(TESTS) else 1)
