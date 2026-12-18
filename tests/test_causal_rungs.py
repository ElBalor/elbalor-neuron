"""Directed causal memory: record_intervention, intervene, override, rollback.

The old self-intervention write is a symmetric rank-1 Hebbian update, so it
cannot tell cause from effect.  These tests pin the new path: a real
experiment do(feature = value) is recorded as a directed total effect in
C_do, read back through ``intervene``, and can be overridden or rolled back.
"""

import numpy as np
import torch

from elbalor import ArchD_STDP_Linear


def _make(n_vars=4, seed=0):
    torch.manual_seed(seed)
    out_features = 4 * n_vars
    layer = ArchD_STDP_Linear(
        n_vars, out_features, num_tasks=None, task_bias_mode="none",
        inference_learning=True, do_self_intervention=False,
        T_low=0.02, T_high=0.98, tau=0.1,
        boredom_threshold=0.02, overheat_threshold=0.98,
    )
    with torch.no_grad():
        layer.weight.zero_()
        for i in range(n_vars):
            layer.weight[i, i] = 1.0 + 0j
        layer.bias.zero_()
        layer.C_proj_in.weight.zero_()
        layer.C_proj_out.weight.zero_()
        for j in range(layer.small_dim):
            layer.C_proj_in.weight[j, j] = 1.0
            layer.C_proj_out.weight[j, j] = 1.0
    for p in layer.parameters():
        p.requires_grad_(False)
    layer.eval()
    return layer


def _confounded(seed=0, n=4000, do=None):
    """Z -> A, Z -> Y, no A -> Y.  Variables: Z=0, A=1, Y=2, N=3.

    ``do`` forces a variable and resamples its descendants, as a real
    intervention does.
    """
    do = do or {}
    rng = np.random.default_rng(seed)
    z = (np.full(n, do[0], np.float32) if 0 in do
         else (rng.random(n) < 0.5).astype(np.float32))
    p_a = np.clip(0.5 + 1.6 * (z - 0.5), 0, 1)
    a = (np.full(n, do[1], np.float32) if 1 in do
         else (rng.random(n) < p_a).astype(np.float32))
    p_y = np.clip(0.5 + 1.6 * (z - 0.5), 0, 1)
    y = (np.full(n, do[2], np.float32) if 2 in do
         else (rng.random(n) < p_y).astype(np.float32))
    noise = (rng.random(n) < 0.5).astype(np.float32)
    return np.stack([z, a, y, noise], axis=1)


def test_record_intervention_is_directed():
    layer = _make()
    obs = _confounded(0)
    # do(A = 1): A has no causal effect on Y
    layer.record_intervention(torch.from_numpy(obs),
                              torch.from_numpy(_confounded(0, do={1: 1.0})), 1)
    # do(Z = 1): Z moves Y
    layer.record_intervention(torch.from_numpy(obs),
                              torch.from_numpy(_confounded(0, do={0: 1.0})), 0)
    c_do = layer.C_do_real
    assert abs(float(c_do[1, 2])) < 0.05, "A -> Y must be ~0"
    assert float(c_do[0, 2]) > 0.5, "Z -> Y must be strong"
    # direction: the reverse edges stay ~0
    assert abs(float(c_do[2, 0])) < 0.05
    assert abs(float(c_do[2, 1])) < 0.05
    # diagonal is 1 (an intervention moves its own feature)
    assert abs(float(c_do[0, 0]) - 1.0) < 0.05


def test_intervene_reads_the_recorded_effect():
    layer = _make()
    obs = _confounded(1)
    layer.record_intervention(torch.from_numpy(obs),
                              torch.from_numpy(_confounded(1, do={0: 1.0})), 0)
    x = torch.from_numpy(obs[:64])
    a = layer.activation_real(x)
    g1 = float(layer.activation_real(torch.tensor([[1.0, 0, 0, 0]]))[0, 0])
    p1 = layer.intervene(a, 0, g1)[:, 2]
    p0 = layer.intervene(a, 0, 0.0)[:, 2]
    delta = float((p1 - p0).mean())
    cal = float(layer.activation_real(torch.tensor([[0, 0, 1.0, 0]]))[0, 2])
    assert abs(delta / cal - float(layer.C_do_real[0, 2])) < 1e-4
    assert delta / cal > 0.5


def test_record_intervention_rejects_no_effect():
    layer = _make()
    obs = _confounded(2)
    try:
        layer.record_intervention(torch.from_numpy(obs),
                                  torch.from_numpy(obs), 0)
    except ValueError:
        return
    raise AssertionError("identical batches must raise ValueError")


def test_override_and_forget_belief():
    layer = _make()
    layer.override_belief(1, 2, 0.0)
    assert float(layer.C_do_real[1, 2]) == 0.0
    layer.override_belief(1, 2, 0.42)
    assert abs(float(layer.C_do_real[1, 2]) - 0.42) < 1e-6
    layer.forget_belief(1, 2)
    assert float(layer.C_do_real[1, 2]) == 0.0
    layer.override_belief(0, 2, 0.9)
    layer.forget_belief(0)
    assert float(layer.C_do_real[0].abs().max()) == 0.0


def test_causal_snapshot_and_rollback():
    layer = _make()
    obs = _confounded(3)
    layer.record_intervention(torch.from_numpy(obs),
                              torch.from_numpy(_confounded(3, do={0: 1.0})), 0)
    snap = layer.causal_snapshot()
    before = layer.C_do_real.clone()
    # a wrong experiment arrives, then is rejected
    layer.record_intervention(torch.from_numpy(obs),
                              torch.from_numpy(_confounded(3, do={1: 1.0})), 1)
    assert not torch.allclose(layer.C_do_real, before)
    layer.restore_causal(snap)
    assert torch.allclose(layer.C_do_real, before)
    assert torch.allclose(layer.C_do_imag, snap["C_do_imag"])


def test_causal_graph_shows_direction_from_C_do():
    layer = _make()
    obs = _confounded(4)
    layer.record_intervention(torch.from_numpy(obs),
                              torch.from_numpy(_confounded(4, do={0: 1.0})), 0)
    layer.record_intervention(torch.from_numpy(obs),
                              torch.from_numpy(_confounded(4, do={1: 1.0})), 1)
    g = layer.build_graph(use_do=True, threshold=0.1)
    assert g.edge_weight(0, 2) > 0.5          # Z -> Y
    assert g.edge_weight(1, 2) < 0.1          # A -> Y is absent
    assert g.edge_weight(2, 0) < 0.1          # no reverse edge


def test_wrapper_exposes_directed_causal_memory():
    from elbalor import ElbalorNeuron
    import torch as _t
    _t.manual_seed(0)
    n = ElbalorNeuron(32)
    assert all(hasattr(n, m) for m in (
        "record_intervention", "intervene", "override_belief", "forget_belief",
        "causal_snapshot", "restore_causal", "see", "do", "imagine",
        "graph", "rung_weights", "describe"))
    x0 = _t.randn(32, 32)
    x1 = x0.clone()
    x1[:, :4] = x1[:, :4] + 1.0
    n.record_intervention(x0, x1, feature=0)
    row = n.core.C_do_real[0]
    assert float(row.abs().max()) > 0.0
    snap = n.causal_snapshot()
    n.override_belief(0, 1, 0.5)
    assert abs(float(n.core.C_do_real[0, 1]) - 0.5) < 1e-6
    n.restore_causal(snap)
    assert abs(float(n.core.C_do_real[0, 1]) - 0.5) > 1e-6
    g = n.graph(0.01, use_do=True)
    assert g.summary()["threshold"] == 0.01


def test_forward_counterfactual_writes_c_do_and_belief():
    """Rung 3 runs inside forward(): no external call, no second projection.

    With do_self_intervention off, forward alone must still abduct, do,
    predict and leave a non-zero C_do, and a large counterfactual error must
    override a belief row. Turning auto_counterfactual off keeps C_do zero.
    """
    layer = _make()
    layer.auto_counterfactual = True
    layer.train()
    torch.manual_seed(0)
    x = torch.complex(torch.randn(8, 4), torch.randn(8, 4))
    before = layer.C_do_real.clone()
    for _ in range(5):
        layer(x)
    assert (layer.C_do_real - before).abs().sum() > 0, "forward wrote no C_do"
    assert torch.isfinite(layer.C_do_real).all()

    off = _make()
    off.auto_counterfactual = False
    off.train()
    for _ in range(5):
        off(x)
    assert off.C_do_real.abs().sum() == 0, "C_do wrote with counterfactual off"

    # Large counterfactual error overrides the strongest belief row.
    ov = _make()
    ov.auto_counterfactual = True
    ov.counterfactual_override_threshold = -1.0
    ov.train()
    ov(x)
    assert ov.C_do_real.abs().max() > 0.0
    assert float(ov.C_do_real.abs().max()) <= ov.C_cap + 1e-6


def test_neuron_forward_does_the_counterfactual():
    from elbalor import ElbalorNeuron
    torch.manual_seed(0)
    n = ElbalorNeuron(32)
    n.core.do_self_intervention = False
    n.train()
    before = n.core.C_do_real.clone()
    n(torch.randn(4, 32))
    assert (n.core.C_do_real - before).abs().sum() > 0
