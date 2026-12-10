"""
Elbàlor Neuron (Type D) — PAPER FIDELITY TEST (against the installed pip pkg)
=============================================================================
Tests that `elbalor-neuron` (PyPI, 0.1.0) does exactly what Architecture D
says (necro/architecture_d.py, §3.5.3 metabolic gradient conservation):

  N1   Orthogonal gradient projection strips the component along W exactly
       (metabolic conservation: nothing is deleted, only re-aimed)
  N2   Blocked gradients become phase rotations: with thermal_mag high
       (permeability p ~ 0), the hook stores a phase_mem update while the
       passing gradient is ~0 — energy conserved as phase, not amplitude
  N3   apply_therma_updates() commits the pending phase/heat writes
  N4   Eval-time continual learning: writes happen in eval() when
       inference_learning=True, and snapshot/restore keeps evals clean

Run:  python tests/test_paper_fidelity.py      (or pytest tests/)
"""
import math
import torch

torch.manual_seed(0)

from elbalor import ArchD_STDP_Linear, project_gradients_orthogonal


# ── N1 ────────────────────────────────────────────────────────────────
def test_n1_orthogonal_projection():
    n = ArchD_STDP_Linear(8, 8, task_bias_mode="emergent", inference_learning=True)
    z = torch.complex(torch.randn(4, 8), torch.zeros(4, 8))
    n(z).real.sum().backward()
    G_before = n.weight.grad.clone()
    project_gradients_orthogonal(n)
    alignment = (n.weight.data.conj() * n.weight.grad).real.sum(dim=1)
    assert float(alignment.abs().max()) < 1e-5, "gradient not orthogonal to W"
    kept = n.weight.grad.norm().item() / G_before.norm().item()
    assert 0.5 < kept <= 1.5, f"projection destroyed the gradient (kept {kept:.2f})"


# ── N2 + N3 ───────────────────────────────────────────────────────────
def test_n2_blocked_gradient_becomes_phase():
    torch.manual_seed(3)
    n = ArchD_STDP_Linear(8, 8, task_bias_mode="emergent",
                          inference_learning=False)
    # Simulate a metabolically frozen neuron: heat ~1 => permeability ~0.
    with torch.no_grad():
        n.thermal_mag.fill_(1.0)
        n.phase_mem.zero_()
    z = torch.complex(torch.randn(16, 8), torch.zeros(16, 8))
    a = n(z)
    a.real.sum().backward()
    # Hook ran during forward: blocked energy was converted, not dropped.
    assert n._pending_phase_mem is not None, "hook did not capture phase"
    stored = n._pending_phase_mem.abs().max().item()
    assert stored > 0.0, "blocked gradient vanished instead of rotating"
    # Permeability ratio: p(T=1) = 1 - tanh(1/0.3) ~= 0.0025. Control: the
    # SAME input through the AWAKE neuron (T=0, p=1). Frozen/awake grad-norm
    # ratio must match the permeability — nothing deleted, only gated.
    grad_frozen = n.weight.grad.norm().item()
    n.zero_grad()
    with torch.no_grad():
        n.thermal_mag.fill_(0.0)
    a2 = n(z)
    a2.real.sum().backward()
    grad_awake = n.weight.grad.norm().item()
    assert grad_awake > 0, "awake neuron passed no gradient"
    ratio = grad_frozen / grad_awake
    assert ratio < 0.02, \
        f"permeability did not attenuate (ratio {ratio:.4f}, expected ~0.0025)"
    # N3: the commit step moves pending writes into the buffers.
    n.apply_updates()
    assert n._pending_phase_mem is None and n._pending_mag is None


# ── N4 ────────────────────────────────────────────────────────────────
def test_n4_inference_learning_and_snapshot():
    n = ArchD_STDP_Linear(8, 8, task_bias_mode="emergent",
                          inference_learning=True)
    n.eval()                                    # EVAL, but learning continues
    x = torch.complex(torch.randn(8, 8), torch.zeros(8, 8))
    C0 = torch.complex(n.C_real, n.C_imag).clone()
    with torch.no_grad():
        n(x)
        n(x)
    # Metabolism runs unconditionally in eval: heat rises...
    assert n.thermal_mag.max().item() > 0, "no metabolic update in eval"
    # ...but the Boring-Shit Filter holds memory writes on a cold neuron
    # (slow_act < boredom_threshold => psi_scale = 0 => no C_obs write).
    C1 = torch.complex(n.C_real, n.C_imag)
    assert torch.equal(C1, C0), "BSF failed to gate a cold neuron"
    # Warm the neuron: enough activity pushes slow_act over the boredom
    # threshold, the gate OPENS, and continual learning begins in eval.
    with torch.no_grad():
        for _ in range(150):
            n(x)
    C2 = torch.complex(n.C_real, n.C_imag)
    assert (C2 - C0).norm().item() > 0, "gates never opened (learning dead)"
    # Snapshot/restore hygiene: an eval must not perturb the living state.
    snap = n.snapshot()
    heat_before = n.thermal_mag.clone()
    with torch.no_grad():
        n(x)
        n.restore(snap)
    assert torch.allclose(n.thermal_mag, heat_before), "snapshot/restore broken"
    # And with inference_learning=False + eval: fully silent.
    n2 = ArchD_STDP_Linear(8, 8, task_bias_mode="emergent",
                           inference_learning=False)
    n2.eval()
    C0b = torch.complex(n2.C_real, n2.C_imag).clone()
    with torch.no_grad():
        n2(x)
    assert torch.equal(torch.complex(n2.C_real, n2.C_imag), C0b), \
        "eval writes with learning disabled"


if __name__ == "__main__":
    tests = [test_n1_orthogonal_projection, test_n2_blocked_gradient_becomes_phase,
             test_n4_inference_learning_and_snapshot]
    print("=" * 60)
    print("Elbàlor Neuron (Type D) — PAPER FIDELITY (installed pip package)")
    print("=" * 60)
    n_pass = 0
    for t in tests:
        try:
            t()
            print(f"  [PASS] {t.__name__}")
            n_pass += 1
        except AssertionError as e:
            print(f"  [FAIL] {t.__name__} — {e}")
    print(f"\n{n_pass}/{len(tests)} PASSED — "
          + ("Type D does what the paper says." if n_pass == len(tests)
             else "FAILURES above."))
    raise SystemExit(0 if n_pass == len(tests) else 1)
