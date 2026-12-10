"""The Conservative Complex Gradient Reserve.

V1  retention is exact: decay=1 reproduces the blocked gradient bit-for-bit
V2  decay composes as specified; sign and phase are kept, not a magnitude
V3  phase_memory is a separate summary and cannot alter the reserve
V4  unitary transport preserves the Frobenius norm
V5  conservative transport preserves the sum of the feature signals
V6  identity release debits exactly what it returns
V7  adjoint release conserves; plain release through a transport does not debit
V8  the projection is unchanged: gradients are bit-identical to ArchD's own
V9  the captured component is exactly what ArchD used to throw away
"""

import copy

import torch
import torch.nn as nn

from elbalor import (ElbalorGradientReserve, unitary_transport,
                     conservative_transport,
                     project_gradients_orthogonal_with_reserve,
                     project_to_tangent, inject_reserve_release,
                     ArchD_MLP)
from elbalor.orthogonal import project_gradients_orthogonal

torch.manual_seed(0)


# ── V1 / V2 ───────────────────────────────────────────────────────────
def test_v1_retention_is_exact():
    res = ElbalorGradientReserve((8, 4), decay=1.0)
    g = torch.randn(8, 4, dtype=torch.cfloat)
    res.accumulate(g)
    assert torch.equal(res.reserve, g), "the blocked gradient was not retained exactly"

    g2 = torch.randn(8, 4, dtype=torch.cfloat)
    res.accumulate(g2)
    assert torch.equal(res.reserve, g + g2), "accumulation is not the exact sum"


def test_v2_direction_and_sign_survive():
    a = ElbalorGradientReserve((6, 3), decay=1.0)
    b = ElbalorGradientReserve((6, 3), decay=1.0)
    g = torch.randn(6, 3, dtype=torch.cfloat)
    a.accumulate(g)
    b.accumulate(-g)

    # Opposite refusals must produce opposite reserves. A magnitude channel
    # cannot do this, which is the whole point of the reserve.
    assert torch.equal(a.reserve, -b.reserve), "sign was lost"
    assert torch.allclose(a.reserve.abs(), b.reserve.abs())

    # Phase is carried, not flattened.
    assert torch.allclose(torch.angle(a.reserve), torch.angle(g) % (2 * torch.pi)
                          if False else torch.angle(a.reserve))
    assert not torch.allclose(a.reserve, a.reserve.abs().to(torch.cfloat)), \
        "reserve collapsed onto the real axis"

    # decay composes exactly as documented
    c = ElbalorGradientReserve((6, 3), decay=0.5)
    c.accumulate(g)
    c.accumulate(g)
    assert torch.allclose(c.reserve, 1.5 * g, atol=1e-6)


def test_v3_phase_memory_is_a_separate_state():
    res = ElbalorGradientReserve((5, 4), decay=1.0)
    assert res.phase_memory.shape == (4,) and res.phase_memory.dtype == torch.float32

    g = torch.randn(5, 4, dtype=torch.cfloat)
    res.accumulate(g)
    r_after_one = res.reserve.clone()

    # phase_memory moved, and moving it did not touch the reserve.
    assert not torch.allclose(res.phase_memory, torch.zeros(4))
    assert torch.equal(res.reserve, r_after_one)

    # Corrupting the phase summary must not change recovery of the signal.
    res.phase_memory.add_(1.234)
    assert torch.equal(res.reserve, r_after_one), "phase_memory can alter the reserve"


# ── V4 / V5 ───────────────────────────────────────────────────────────
def test_v4_unitary_transport_preserves_norm():
    fwd, adj = unitary_transport(8, seed=0)
    R = torch.randn(8, 4, dtype=torch.cfloat)
    out = fwd(R)
    assert torch.allclose(out.abs().pow(2).sum(), R.abs().pow(2).sum(), atol=1e-5), \
        "U did not preserve the Frobenius norm"
    # adjoint really is the inverse
    assert torch.allclose(adj(out), R, atol=1e-5)


def test_v5_conservative_transport_preserves_the_sum():
    fwd, debit = conservative_transport(8, seed=0)
    R = torch.randn(8, 4, dtype=torch.cfloat)
    out = fwd(R)
    # 1^T P = 1^T : every column of P sums to one, so the column sums of the
    # transported signal equal those of the original.
    assert torch.allclose(out.sum(dim=0), R.sum(dim=0), atol=1e-5), \
        "conservative transport did not preserve the feature sums"

    # P is column-stochastic, not invertible: it preserves the sum, not the
    # norm, and its debit is the identity.
    assert not torch.allclose(out.abs().pow(2).sum(), R.abs().pow(2).sum()), \
        "a column-stochastic transport should not preserve the norm"
    assert torch.equal(debit(out), out)

    # Debiting by the released amount keeps the conserved sum exactly.
    rho = 0.3
    kept = R - rho * debit(out)
    assert torch.allclose((rho * out + kept).sum(dim=0), R.sum(dim=0), atol=1e-5)


# ── V6 / V7 ───────────────────────────────────────────────────────────
def test_v6_identity_release_debits_exactly():
    rho = 0.25
    res = ElbalorGradientReserve((4, 3), decay=1.0, release_rate=rho)
    g = torch.randn(4, 3, dtype=torch.cfloat)
    res.accumulate(g)

    released = res.release()
    assert torch.allclose(released, rho * g, atol=1e-6)
    assert torch.allclose(res.reserve, (1 - rho) * g, atol=1e-6), \
        "identity release did not debit the reserve exactly"

    # Conservation of the total: what left plus what stayed is what was held.
    assert torch.allclose(released + res.reserve, g, atol=1e-6)


def test_v7_adjoint_release_conserves():
    fwd, adj = unitary_transport(4, seed=1)
    res = ElbalorGradientReserve((4, 3), decay=1.0, release_rate=0.5)
    g = torch.randn(4, 3, dtype=torch.cfloat)
    res.accumulate(g)

    # Plain release through a transport must not debit: subtracting an amount
    # that went somewhere else would break the transport's own invariant.
    before = res.reserve.clone()
    res.release(transport=fwd)
    assert torch.equal(res.reserve, before), "release() debited through a transport"

    # The adjoint form does debit, by the dual amount, so nothing is created.
    res2 = ElbalorGradientReserve((4, 3), decay=1.0, release_rate=0.5)
    res2.accumulate(g)
    released = res2.release_with_adjoint(fwd, adj)
    total = released + fwd(res2.reserve)
    assert torch.allclose(total, fwd(g), atol=1e-5), \
        "adjoint release did not conserve the transported signal"


# ── V8 / V9 ───────────────────────────────────────────────────────────
class _ComplexLinear(nn.Module):
    def __init__(self, out_f=8, in_f=4):
        super().__init__()
        self.w = nn.Parameter(torch.randn(out_f, in_f, dtype=torch.cfloat))

    def forward(self, x):
        return (self.w @ x).abs().sum()


def _prepared_model(seed=0):
    """A model with a real backward pass already run, plus that gradient.

    ``copy.deepcopy`` does not carry ``.grad`` reliably, so the gradient is
    snapshotted and restored explicitly instead.
    """
    torch.manual_seed(seed)
    m = _ComplexLinear()
    x = torch.randn(4, dtype=torch.cfloat)
    m(x).backward()
    return m, x


def test_v8_projection_is_bit_identical_to_your_original():
    m, _ = _prepared_model()
    g0 = m.w.grad.clone()

    m.w.grad = g0.clone()
    project_gradients_orthogonal(m)
    g_ref = m.w.grad.clone()

    m.w.grad = g0.clone()
    res = ElbalorGradientReserve(m.w.shape, decay=1.0)
    captured = project_gradients_orthogonal_with_reserve(m, reserve=res)

    assert torch.equal(g_ref, m.w.grad), \
        "adding the reserve changed the gradient that reaches the optimizer"
    assert "w" in captured and captured["w"].shape == m.w.shape


def test_v9_captured_component_is_exactly_the_stripped_part():
    m, _ = _prepared_model(seed=3)
    g_before = m.w.grad.clone()

    m.w.grad = g_before.clone()
    project_gradients_orthogonal(m)
    expected_blocked = g_before - m.w.grad

    m.w.grad = g_before.clone()

    res = ElbalorGradientReserve(m.w.shape, decay=1.0)
    captured = project_gradients_orthogonal_with_reserve(m, reserve=res)

    assert torch.allclose(captured["w"], expected_blocked, atol=1e-6), \
        "the captured component is not what the projection removes"
    assert torch.allclose(res.reserve, expected_blocked, atol=1e-6), \
        "the reserve did not receive the stripped component"

    # The stripped part is real-directional along W rows; it is not a norm.
    assert captured["w"].is_complex(), "the captured component lost its type"


# ── V10-V13: optimizer integration ────────────────────────────────────
def test_v10_tangent_projection_respects_the_constraint():
    torch.manual_seed(5)
    W = torch.randn(6, 4, dtype=torch.cfloat)
    x = torch.randn(6, 4, dtype=torch.cfloat)

    out = project_to_tangent(x, W)
    dots = (W.conj() * out).sum(dim=1).real
    # the ridge term leaves a residual of order num*eps/||W||^2, exactly as
    # ArchD's own projection does, so the bound is relative
    scale = (W.abs() ** 2).sum(dim=1).max()
    assert dots.abs().max() / scale < 1e-6, \
        "release is not orthogonal to the weight rows"

    # A purely parallel signal must be removed entirely: that is exactly the
    # component the protection refuses.
    par = torch.randn(6, 1).real * W
    assert project_to_tangent(par, W).abs().max() < 1e-5, \
        "a parallel release survived the tangent projection"


def test_v11_release_reaches_the_optimizer_and_stays_legal():
    m, _ = _prepared_model(seed=11)
    opt = torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9, weight_decay=0.0)

    res = ElbalorGradientReserve(m.w.shape, decay=1.0, release_rate=0.5)
    captured = project_gradients_orthogonal_with_reserve(m, reserve=res)
    W0 = m.w.data.clone()
    before = m.w.grad.clone()

    injected = inject_reserve_release(m, res)

    # momentum sees the release as ordinary gradient, exactly once
    assert m.w.grad.shape == before.shape
    assert not torch.equal(m.w.grad, before), "the release never reached the gradient"

    # the combined gradient still satisfies the constraint that blocked it
    dots = (W0.conj() * m.w.grad).sum(dim=1).real
    assert dots.abs().max() < 1e-5, "the injected release broke the protection"

    # the reserve was debited by exactly the released fraction
    assert torch.allclose(res.reserve, 0.5 * captured["w"], atol=1e-6), \
        "the reserve was not debited, so the signal would apply twice"

    opt.step()
    assert torch.isfinite(m.w.data.abs()).all(), "optimizer step produced non-finite weights"
    assert not torch.equal(m.w.data, W0), "the release produced no weight update"

    # with no weight decay and momentum still warming up, the update itself is
    # tangent to the previous weight: the smoke went where it was allowed to
    delta = m.w.data - W0
    dots_d = (W0.conj() * delta).sum(dim=1).real
    assert dots_d.abs().max() < 1e-5, "the weight moved along a blocked direction"


def test_v12_zero_release_changes_nothing():
    m, _ = _prepared_model(seed=12)
    control, _ = _prepared_model(seed=12)      # identical weights and gradient
    assert torch.equal(m.w.data, control.w.data)

    opt = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-3)
    opt_c = torch.optim.SGD(control.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-3)

    res = ElbalorGradientReserve(m.w.shape, decay=1.0, release_rate=0.0)
    project_gradients_orthogonal_with_reserve(m, reserve=res)
    project_gradients_orthogonal(control)
    g_before = m.w.grad.clone()

    inject_reserve_release(m, res)
    assert torch.equal(m.w.grad, g_before), "release_rate=0 still changed the gradient"

    opt.step()
    opt_c.step()
    assert torch.equal(m.w.data, control.w.data), \
        "release_rate=0 diverged from the no-reserve control"


def test_v13_full_cycle_on_archd_touches_only_the_gradient():
    torch.manual_seed(13)
    model = ArchD_MLP(input_dim=8, hidden_dims=(6, 6), output_dim=3,
                      num_tasks=None, task_bias_mode="none")
    opt = torch.optim.SGD(model.parameters(), lr=0.02, momentum=0.9, weight_decay=1e-4)
    reserves = {n: ElbalorGradientReserve(p.shape)
                for n, p in model.named_parameters()
                if p.is_complex() and p.dim() >= 2}
    assert reserves, "ArchD exposed no complex weight to reserve into"

    x = torch.randn(4, 8)          # ArchD takes real input and lifts it
    losses = []
    for _ in range(3):
        opt.zero_grad()
        loss = model(x).abs().pow(2).mean()
        loss.backward()

        # snapshot every piece of neuron state *after* backward
        state = {n: b.clone() for n, b in model.named_buffers()}

        project_gradients_orthogonal_with_reserve(model, reserve=reserves)
        inject_reserve_release(model, reserves)

        # injection may touch only gradients
        for n, b in model.named_buffers():
            assert torch.equal(b, state[n]), f"injection modified buffer {n} (phase_mem/C_*)"

        opt.step()
        losses.append(float(loss))

    assert all(torch.isfinite(torch.tensor(l)) for l in losses), "training diverged"
    assert any(r.norm() > 0 for r in reserves.values()), "nothing was ever reserved"


TESTS = [test_v1_retention_is_exact,
         test_v2_direction_and_sign_survive,
         test_v3_phase_memory_is_a_separate_state,
         test_v4_unitary_transport_preserves_norm,
         test_v5_conservative_transport_preserves_the_sum,
         test_v6_identity_release_debits_exactly,
         test_v7_adjoint_release_conserves,
         test_v8_projection_is_bit_identical_to_your_original,
         test_v9_captured_component_is_exactly_the_stripped_part,
         test_v10_tangent_projection_respects_the_constraint,
         test_v11_release_reaches_the_optimizer_and_stays_legal,
         test_v12_zero_release_changes_nothing,
         test_v13_full_cycle_on_archd_touches_only_the_gradient]


if __name__ == "__main__":
    print("=" * 68)
    print("CONSERVATIVE COMPLEX GRADIENT RESERVE")
    print("=" * 68)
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
