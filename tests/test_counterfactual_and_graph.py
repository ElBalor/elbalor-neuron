"""Rung-3 counterfactual and explicit-graph tests."""

import torch
import torch.nn.functional as F

from elbalor import ArchD_STDP_Linear, CausalGraph


def _cx(b, f): return torch.randn(b, f, dtype=torch.cfloat)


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


def _preload_memory(layer, std=0.1):
    """
    Simulate a trained memory.

    C_proj_out is zero-initialized by design — it's a residual readout
    that starts silent. Tests that exercise the query path must give it
    non-zero weights, otherwise every readout is exactly zero and every
    intervention produces the same answer.
    """
    with torch.no_grad():
        layer.C_real.normal_(0, std)
        layer.C_imag.normal_(0, std / 2)
        layer.C_do_real.normal_(0, std)
        layer.C_do_imag.normal_(0, std / 2)
        layer.C_proj_out.weight.normal_(0, std)


# ─────────────────────────────────────────────────────────────
# Rung 3 — counterfactual query
# ─────────────────────────────────────────────────────────────
def test_counterfactual_shape_and_finiteness():
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=3)
    _preload_memory(layer)

    a_obs = torch.randn(4, 32)
    y_obs = torch.randn(4, 32)

    cf = layer.counterfactual_query(a_obs, y_obs,
                                    intervention_idx=[0, 1],
                                    intervention_value=0.0)
    assert cf.shape == (4, 32)
    assert torch.isfinite(cf).all()


def test_counterfactual_abduction_identity():
    """Same input, same intervention, twice → identical output."""
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=3,
                              do_self_intervention=False)
    _preload_memory(layer)

    a_obs = torch.randn(4, 32)
    y_obs = torch.randn(4, 32)

    cf1 = layer.counterfactual_query(a_obs, y_obs, [0], 0.0)
    cf2 = layer.counterfactual_query(a_obs, y_obs, [0], 0.0)
    assert torch.allclose(cf1, cf2)


def test_counterfactual_changes_with_intervention():
    """Different intervention values must yield different counterfactuals."""
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=3)
    _preload_memory(layer)

    a_obs = torch.randn(4, 32)
    y_obs = torch.randn(4, 32)

    cf_a = layer.counterfactual_query(a_obs, y_obs, [0, 1], 0.0)
    cf_b = layer.counterfactual_query(a_obs, y_obs, [0, 1], 1.0)
    cf_c = layer.counterfactual_query(a_obs, y_obs, [0, 1], -1.0)

    assert not torch.allclose(cf_a, cf_b)
    assert not torch.allclose(cf_a, cf_c)
    assert not torch.allclose(cf_b, cf_c)


def test_counterfactual_differs_from_do_query():
    """
    Rung 2 vs rung 3 must produce different outputs. do_query gives
    the average interventional effect; counterfactual_query conditions
    on the observed context via abduction.
    """
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=3)
    _preload_memory(layer)

    a_obs = torch.randn(4, 32)
    y_obs = torch.randn(4, 32)

    rung2 = layer.do_query(a_obs, [0, 1], 0.0)
    rung3 = layer.counterfactual_query(a_obs, y_obs, [0, 1], 0.0)

    assert rung2.shape == rung3.shape == (4, 32)
    assert not torch.allclose(rung2, rung3), \
        "rung 2 and rung 3 produced identical output — abduction is a no-op"


# ─────────────────────────────────────────────────────────────
# Explicit graph
# ─────────────────────────────────────────────────────────────
def test_graph_builds_from_layer():
    """Simulated trained memory → graph has nodes and edges."""
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=3)
    with torch.no_grad():
        layer.C_real.normal_(0, 0.1)
        layer.C_imag.normal_(0, 0.05)

    graph = layer.build_graph(threshold=1e-3)
    assert len(graph.nodes) > 0, "graph has no nodes"
    assert len(graph.edges) > 0, "graph has no edges"

    s = graph.summary()
    assert s["num_edges"] == len(graph.edges)
    assert s["avg_weight"] > 0


def test_graph_parents_and_children():
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=3)
    with torch.no_grad():
        layer.C_real.normal_(0, 0.1)
        layer.C_imag.normal_(0, 0.05)

    graph = layer.build_graph(threshold=1e-3)

    for j in list(graph.nodes)[:5]:
        parents = graph.parents(j)
        for p in parents:
            assert (p, j) in graph.edges
    for i in list(graph.nodes)[:5]:
        children = graph.children(i)
        for c in children:
            assert (i, c) in graph.edges


def test_graph_do_surgery_removes_incoming_edges():
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=3)
    with torch.no_grad():
        layer.C_real.normal_(0, 0.1)
        layer.C_imag.normal_(0, 0.05)

    graph = layer.build_graph(threshold=1e-3)
    if not graph.nodes:
        return

    target = list(graph.nodes)[0]
    parents_before = graph.parents(target)

    after = graph.do_surgery(target)
    parents_after = after.parents(target)

    assert parents_after == [], \
        f"do_surgery did not remove incoming edges: {parents_after}"
    assert len(after.edges) == len(graph.edges) - len(parents_before)


def test_graph_adjacency_matrix():
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=3)
    with torch.no_grad():
        layer.C_real.normal_(0, 0.1)
        layer.C_imag.normal_(0, 0.05)

    graph = layer.build_graph(threshold=1e-3)
    A = graph.adjacency_matrix()
    if A.numel() == 0:
        return
    assert A.diagonal().abs().sum().item() == 0.0
    assert (A >= 0).all()


def test_top_edges_sorted():
    torch.manual_seed(0)
    layer = ArchD_STDP_Linear(16, 32, num_tasks=3)
    with torch.no_grad():
        layer.C_real.normal_(0, 0.1)
        layer.C_imag.normal_(0, 0.05)

    graph = layer.build_graph(threshold=1e-3)
    top = graph.top_edges(k=5)
    if len(top) < 2:
        return
    weights = [t[2] for t in top]
    assert weights == sorted(weights, reverse=True)


if __name__ == "__main__":
    import sys, traceback
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed, failed = 0, []
    for t in tests:
        try:
            t(); print(f"  PASS  {t.__name__}"); passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
            failed.append((t.__name__, traceback.format_exc()))
    print(f"\n{passed}/{len(tests)} passed")
    if failed:
        for name, tb in failed:
            print("\n" + "=" * 60); print(name); print("=" * 60); print(tb)
        sys.exit(1)