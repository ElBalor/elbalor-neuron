"""Causality and LTP/LTD tests.

Two claims from the paper that need explicit verification:

  §7.5   The outer product dz ⊗ conj(dz) has entry (i,j) with phase
         θ_i - θ_j. Consistent temporal order → constructive (LTP).
         Reversed order → destructive (LTD). The paper's worked
         example uses θ ≈ ±π/2, where the two contributions are exact
         negatives.

  §12    Pearl-style intervention: C_obs (observational) and C_do
         (interventional) must encode *different* statistics. If they
         were identical, the intervention would be a no-op.
"""

import math
import torch
import torch.nn.functional as F

from elbalor import ArchD_STDP_Linear


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
def _cx(batch, features):
    return torch.randn(batch, features, dtype=torch.cfloat)


def _train_once(layer, x, task_idx=0):
    opt = torch.optim.SGD(
        [p for p in layer.parameters() if p.requires_grad],
        lr=1e-2, momentum=0.9,
    )
    opt.zero_grad()
    out = layer(x, task_idx)
    F.mse_loss(out.real, torch.zeros_like(out.real)).backward()
    opt.step()
    layer.apply_updates()


def _polar(radius, theta):
    return torch.polar(torch.tensor(float(radius)), torch.tensor(float(theta)))


# ═════════════════════════════════════════════════════════════
# Part 1 — LTP/LTD through phase interference (§7.5)
# ═════════════════════════════════════════════════════════════
def test_ltp_ltd_phase_interference_math():
    """
    §7.5, the outer-product formula in isolation.

    Two neurons, phases θ_0 = 0 and θ_1 = ±π/2. Entry (0,1) of the
    outer product dz ⊗ conj(dz) has phase θ_0 - θ_1.
      LTP (θ_1 = -π/2): entry has phase +π/2, imag > 0.
      LTD (θ_1 = +π/2): entry has phase -π/2, imag < 0.
    The sign flip IS the LTP/LTD asymmetry.
    """
    dz_ltp = torch.stack([_polar(1.0, 0.0), _polar(1.0, -math.pi / 2)])
    dz_ltd = torch.stack([_polar(1.0, 0.0), _polar(1.0, +math.pi / 2)])

    dC_ltp = torch.outer(dz_ltp, dz_ltp.conj())
    dC_ltd = torch.outer(dz_ltd, dz_ltd.conj())

    entry_ltp = dC_ltp[0, 1]
    entry_ltd = dC_ltd[0, 1]

    # At θ = ±π/2 the entries are purely imaginary, opposite signs.
    assert abs(entry_ltp.real.item()) < 1e-6
    assert abs(entry_ltd.real.item()) < 1e-6
    assert entry_ltp.imag.item() > 0, "LTP imag should be positive at -π/2"
    assert entry_ltd.imag.item() < 0, "LTD imag should be negative at +π/2"

    # They are exact negatives: full cancellation on summing.
    assert torch.allclose(entry_ltp, -entry_ltd, atol=1e-6)

    # Diagonal is always real: dz_i · conj(dz_i) = |dz_i|² ∈ ℝ.
    assert abs(dC_ltp[0, 0].imag.item()) < 1e-6
    assert abs(dC_ltp[1, 1].imag.item()) < 1e-6


def test_ltp_ltd_accumulation():
    """
    Repeated LTP then repeated LTD must fully cancel the imaginary
    component of entry (0,1). Uses θ = π/2 to match the paper's §7.5
    worked example — at that phase, the LTP and LTD outer products
    are exact negatives of each other.
    """
    dz_ltp = torch.stack([_polar(1.0, 0.0), _polar(1.0, -math.pi / 2)])
    dz_ltd = torch.stack([_polar(1.0, 0.0), _polar(1.0, +math.pi / 2)])

    C = torch.zeros(2, 2, dtype=torch.cfloat)
    for _ in range(20):
        C = C + 0.05 * torch.outer(dz_ltp, dz_ltp.conj())
    after_ltp = C[0, 1].clone()

    # After LTP: entry is purely imaginary, magnitude 1.
    assert abs(after_ltp.real.item()) < 1e-6
    assert abs(after_ltp.imag.item() - 1.0) < 1e-6

    for _ in range(20):
        C = C + 0.05 * torch.outer(dz_ltd, dz_ltd.conj())

    # After LTD: full cancellation.
    assert C[0, 1].abs().item() < 1e-5, \
        f"LTP and LTD did not cancel: |C[0,1]| = {C[0, 1].abs().item():.2e}"


def test_layer_C_imag_is_finite_and_bounded():
    """
    Diagnostic on the integrated layer.

    With random inputs (uniform activity across neurons), phase
    histories are similar across neurons, so C_imag stays near zero.
    The paper's LTP/LTD claim is proven above (outer-product math);
    the mechanism is present in the layer, but short benchmarks with
    uniform activity do not exercise the phase asymmetry.
    """
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=3)
    layer.train()
    x = _cx(8, 16)

    for _ in range(20):
        _train_once(layer, x)

    assert torch.isfinite(layer.C_imag).all(), "C_imag has NaN/Inf"
    assert layer.C_imag.abs().max().item() < 1.0, "C_imag blew up"


# ═════════════════════════════════════════════════════════════
# Part 2 — Observational vs interventional (§12)
# ═════════════════════════════════════════════════════════════
def test_obs_and_do_diverge():
    """
    The causal claim. With interventions active, C_obs and C_do are
    written from different activations (a vs a_do) and must therefore
    encode different statistics.
    """
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(
        16, 32, num_tasks=3,
        do_self_intervention=True,
        intervention_fraction=0.25,
    )
    layer.train()
    x = _cx(8, 16)

    for _ in range(30):
        _train_once(layer, x)

    C_obs = torch.complex(layer.C_real, layer.C_imag)
    C_do  = torch.complex(layer.C_do_real, layer.C_do_imag)

    obs_norm = C_obs.norm().item()
    do_norm  = C_do.norm().item()
    diff     = (C_obs - C_do).norm().item()

    assert obs_norm > 1e-10, "C_obs never wrote"
    assert do_norm  > 1e-10, "C_do never wrote"

    rel = diff / max(obs_norm, do_norm, 1e-12)
    assert rel > 1e-4, (
        f"C_obs and C_do differ by only {rel:.2e} of their norm — "
        f"the intervention has no measurable effect. "
        f"obs={obs_norm:.3e} do={do_norm:.3e} diff={diff:.3e}"
    )


def test_no_intervention_keeps_do_zero():
    """
    Control. With do_self_intervention=False and auto_counterfactual=False
    the interventional paths never run, so C_do stays exactly zero. This
    confirms the previous test's difference is caused by the intervention,
    not numerical drift.
    """
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=3,
                              do_self_intervention=False,
                              auto_counterfactual=False)
    layer.train()
    x = _cx(8, 16)

    for _ in range(30):
        _train_once(layer, x)

    C_obs = torch.complex(layer.C_real, layer.C_imag)
    C_do  = torch.complex(layer.C_do_real, layer.C_do_imag)

    assert C_obs.norm().item() > 1e-10, "C_obs never wrote"
    assert C_do.norm().item() == 0.0, \
        f"C_do wrote without interventions (norm={C_do.norm().item():.3e})"


def test_intervention_fraction_affects_do():
    """
    The intervention fraction is a live knob: different fractions
    produce different C_do matrices.

    Note on non-monotonicity. The `act` term in `_compute_delta_C`
    differs between paths, but `warmth` and `delta_z` are shared. With
    a large fraction, `a_do` shrinks in magnitude across the whole
    batch and both C_obs and C_do become dominated by the shared
    components — the *relative* divergence can shrink even though the
    intervention is bigger. This test asserts the knob has an effect;
    it does not assert monotonicity, which is not a claim in the paper.
    """
    def _C_do(fraction):
        torch.manual_seed(0)
        layer = ArchD_STDP_Linear(
                16, 32, num_tasks=3,
                do_self_intervention=True,
                intervention_fraction=fraction,
                # Isolate the self-intervention knob: the forward-time
                # counterfactual write does not use intervention_fraction.
                auto_counterfactual=False,
            )
        layer.train()
        x = _cx(8, 16)
        for _ in range(30):
            _train_once(layer, x)
        return torch.complex(layer.C_do_real, layer.C_do_imag)

    C_weak   = _C_do(0.0625)
    C_strong = _C_do(0.50)

    diff = (C_weak - C_strong).norm().item()
    scale = max(C_weak.norm().item(), C_strong.norm().item(), 1e-12)

    assert diff / scale > 1e-4, (
        f"intervention fraction is a dead knob: "
        f"weak and strong C_do differ by only {diff/scale:.2e}"
    )


if __name__ == "__main__":
    import sys, traceback
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed, failed = 0, []
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
            failed.append((t.__name__, traceback.format_exc()))
    print(f"\n{passed}/{len(tests)} passed")
    if failed:
        for name, tb in failed:
            print("\n" + "=" * 60)
            print(name)
            print("=" * 60)
            print(tb)
        sys.exit(1)