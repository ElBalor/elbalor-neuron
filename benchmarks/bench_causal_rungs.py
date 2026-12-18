"""Controlled causal benchmark for the Elbàlor neuron's three rungs.

What is measured
----------------
Do the neuron's causal matrices answer *causal* questions better than a
plain associational learner?

Tiny structural causal models (SCMs) with known ground truth.  Every row of
the result tables compares three learners on the same questions:

  * association baseline : the standard "fit the data" learner.  It reads
    P(Y | A) from observational samples (conditional difference).  It has no
    way to know what happens under do(A).
  * neuron, 0.2.6 path    : the self-intervention Complex-STDP write that
    runs inside ``forward`` (symmetric rank-1, no real experiments).
  * neuron, rung 2/3 path : ``record_intervention`` learns the directed total
    effect from real experimental batches, and ``intervene`` reads it.

Tasks
-----
1. confounding  -- Z -> A, Z -> Y, no A -> Y.  Observation says A moves Y;
   intervention says it does not.
2. chain        -- X -> Y -> M.  Association is symmetric; intervention has a
   direction.
3. counterfactual -- X -> Y with additive noise.  The rung-3 prediction for
   an observed unit must beat the population do-prediction.

Wiring (disclosed)
------------------
The benchmark aligns the neuron's memory subspace with the task variables
(identity weight and identity read/write projections), so a matrix entry means
"influence of variable i on variable j".  The code under test is the real
``ArchD_STDP_Linear``: its activation, its self-intervention writes, its
``do_query``, and the new ``record_intervention`` / ``intervene`` path.
Nothing in the neuron arms is trained with labels.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from elbalor import ArchD_STDP_Linear


# ----------------------------------------------------------------------
# SCMs (binary variables, values in {0, 1})
# ----------------------------------------------------------------------
@dataclass
class SCM:
    name: str
    n_vars: int
    names: list[str]
    parents: dict[int, list[int]]
    bias: dict[int, float] = field(default_factory=dict)
    weights: dict[tuple[int, int], float] = field(default_factory=dict)

    def sample(self, n, rng, do=None):
        """Sample n rows. ``do``: {var: value} forces a variable."""
        do = do or {}
        x = np.zeros((n, self.n_vars), dtype=np.float32)
        for j in range(self.n_vars):
            if j in do:
                x[:, j] = do[j]
                continue
            p = self.bias.get(j, 0.5)
            for i in self.parents.get(j, []):
                p = p + self.weights.get((i, j), 1.0) * (x[:, i] - 0.5)
            p = np.clip(p, 0.0, 1.0)
            x[:, j] = (rng.random(n) < p).astype(np.float32)
        return x


def confounding_scm():
    """Z -> A, Z -> Y, no direct A -> Y.  A and Y look correlated."""
    return SCM(
        name="confounding", n_vars=4, names=["Z", "A", "Y", "N"],
        parents={1: [0], 2: [0], 3: []},
        bias={0: 0.5, 1: 0.5, 2: 0.5, 3: 0.5},
        weights={(0, 1): 1.6, (0, 2): 1.6},
    )


def chain_scm():
    """X -> Y -> M.  X and M are correlated through Y."""
    return SCM(
        name="chain", n_vars=4, names=["X", "Y", "M", "N"],
        parents={1: [0], 2: [1], 3: []},
        bias={0: 0.5, 1: 0.5, 2: 0.5, 3: 0.5},
        weights={(0, 1): 1.8, (1, 2): 1.8},
    )


# ----------------------------------------------------------------------
# Neuron wiring
# ----------------------------------------------------------------------
def make_neuron(n_vars, seed=0, intervention_fraction=0.25, n_channels=None):
    """ArchD core wired 1:1 to the variables.

    out_features = 4 * n_vars so the memory subspace small_dim == n_vars.
    Channels 0..n_vars-1 are the variables; the rest stay silent.
    """
    torch.manual_seed(seed)
    n_channels = n_channels or n_vars
    out_features = 4 * n_channels
    layer = ArchD_STDP_Linear(
        n_channels, out_features, num_tasks=None, task_bias_mode="none",
        inference_learning=True, intervention_fraction=intervention_fraction,
        intervention_value=0.0, do_self_intervention=True,
        T_low=0.02, T_high=0.98, tau=0.1,
        boredom_threshold=0.02, overheat_threshold=0.98,
    )
    with torch.no_grad():
        layer.weight.zero_()
        for i in range(n_channels):
            layer.weight[i, i] = 1.0 + 0j
        layer.bias.zero_()
        # rows 0..small_dim-1 select the variable channels
        layer.C_proj_in.weight.zero_()
        for j in range(layer.small_dim):
            layer.C_proj_in.weight[j, j] = 1.0
        layer.C_proj_out.weight.zero_()
        for j in range(layer.small_dim):
            layer.C_proj_out.weight[j, j] = 1.0
    for p in layer.parameters():
        p.requires_grad_(False)
    layer.eval()               # inference_learning=True keeps memory writes on
    return layer


def stream_old(layer, data, epochs=4, batch=1):
    """Feed samples through forward: the pre-existing self-intervention path."""
    n = data.shape[0]
    with torch.enable_grad():
        for _ in range(epochs):
            order = torch.randperm(n)
            for start in range(0, n, batch):
                idx = order[start:start + batch]
                xb = torch.from_numpy(data[idx.numpy()]).float()
                xb = torch.complex(xb, torch.zeros_like(xb))
                layer(xb)


def calibrate(layer, n_vars):
    """g(1) - g(0): activation change per binary variable. Same for each."""
    x0 = torch.zeros(1, layer.in_features)
    x1 = torch.zeros(1, layer.in_features)
    x1[0, :n_vars] = 1.0
    a0 = layer.activation_real(x0)[0, :n_vars]
    a1 = layer.activation_real(x1)[0, :n_vars]
    return (a1 - a0)          # per-channel activation step


def learn_neuron_new(scm, seed=0, n_exp=3000, repeats=3, eta=1.0):
    """Record real do-experiments for every variable."""
    n = scm.n_vars
    layer = make_neuron(n, seed=seed)
    for i in range(n):
        for r in range(repeats):
            rng = np.random.default_rng(10_000 * seed + 100 * i + r)
            x_obs = scm.sample(n_exp, rng)
            x_do = scm.sample(n_exp, rng, do={i: 1})
            layer.record_intervention(
                torch.from_numpy(x_obs), torch.from_numpy(x_do), i, eta=eta)
    return layer


def neuron_new_effect(layer, scm, cause, target, seed=0, n=256):
    """do(cause=1) vs do(cause=0) on target, in probability units."""
    rng = np.random.default_rng(20_000 + seed)
    x = torch.from_numpy(scm.sample(n, rng))
    a = layer.activation_real(x)
    cal = calibrate(layer, scm.n_vars)
    g1 = calibrate(layer, scm.n_vars)[cause].item()
    pred1 = layer.intervene(a, cause, g1)[:, target]
    pred0 = layer.intervene(a, cause, 0.0)[:, target]
    delta_act = float((pred1 - pred0).mean())
    return delta_act / float(cal[target])


def neuron_old_effect(layer, scm, cause, target, seed=0, n=256):
    """The 0.2.6 path: self-intervention memory read with do_query."""
    rng = np.random.default_rng(20_000 + seed)
    x = torch.from_numpy(scm.sample(n, rng))
    a = layer.activation_real(x)
    cal = calibrate(layer, scm.n_vars)
    g1 = cal[cause].item()
    # do_query reads C_do through its own projection; C_do lives in memory space
    q1 = layer.do_query(a, cause, intervention_value=g1)[:, target]
    q0 = layer.do_query(a, cause, intervention_value=0.0)[:, target]
    return float((q1 - q0).mean()) / float(cal[target])


# ----------------------------------------------------------------------
# Task 1 and 2: binary SCMs
# ----------------------------------------------------------------------
def true_effect(scm, cause, target, n=40_000, seed=0):
    rng1 = np.random.default_rng(1234 + seed)
    rng0 = np.random.default_rng(1234 + seed)
    d1 = scm.sample(n, rng1, do={cause: 1})
    d0 = scm.sample(n, rng0, do={cause: 0})
    return float(d1[:, target].mean() - d0[:, target].mean())


def obs_effect(data, cause, target):
    y = data[:, target]
    x = data[:, cause]
    return float(y[x > 0.5].mean() - y[x <= 0.5].mean())


def run_binary_task(scm, queries, seeds=(0, 1, 2), epochs=2):
    """queries: list of (cause, target) pairs to report."""
    n = 2000
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        data = scm.sample(n, rng)
        old = make_neuron(scm.n_vars, seed=seed)
        stream_old(old, data, epochs=epochs, batch=1)
        new = learn_neuron_new(scm, seed=seed)
        for (c, t) in queries:
            rows.append({
                "seed": seed,
                "cause": scm.names[c], "target": scm.names[t],
                "true": true_effect(scm, c, t, seed=seed),
                "association": obs_effect(data, c, t),
                "neuron_old": neuron_old_effect(old, scm, c, t),
                "neuron_new": neuron_new_effect(new, scm, c, t, seed=seed),
            })
    return rows


def summarize(rows):
    out = []
    seen = []
    for r in rows:
        key = (r["cause"], r["target"])
        if key not in seen:
            seen.append(key)
    for c, t in seen:
        rs = [r for r in rows if (r["cause"], r["target"]) == (c, t)]
        out.append({
            "query": f"do({c}) -> {t}",
            "true": float(np.mean([r["true"] for r in rs])),
            "association": float(np.mean([r["association"] for r in rs])),
            "neuron_old": float(np.mean([r["neuron_old"] for r in rs])),
            "neuron_new": float(np.mean([r["neuron_new"] for r in rs])),
            "n_seeds": len(rs),
        })
    return out


def mae(rows, arm):
    return float(np.mean([abs(r[arm] - r["true"]) for r in rows]))


# ----------------------------------------------------------------------
# Task 3: counterfactual (continuous linear SCM X -> Y)
# ----------------------------------------------------------------------
def run_counterfactual(seed=0, slope=0.8, noise=0.3, n_units=300):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    # one neuron per task: channels = [X, Y] (plus silent channels)
    layer = make_neuron(2, seed=seed)
    # --- learn from observational and interventional batches
    for r in range(3):
        x_obs = np.zeros((3000, 2), dtype=np.float32)
        x_obs[:, 0] = rng.normal(0, 1.0, 3000)
        x_obs[:, 1] = slope * x_obs[:, 0] + rng.normal(0, noise, 3000)
        x_do = np.zeros((3000, 2), dtype=np.float32)
        x_do[:, 0] = 1.0
        x_do[:, 1] = slope * 1.0 + rng.normal(0, noise, 3000)
        layer.record_intervention(torch.from_numpy(x_obs),
                                  torch.from_numpy(x_do), 0, eta=1.0)

    # --- units to ask about
    x = rng.normal(0, 1.0, n_units).astype(np.float32)
    y = slope * x + rng.normal(0, noise, n_units).astype(np.float32)
    units = np.stack([x, y], axis=1)
    a_obs = layer.activation_real(torch.from_numpy(units))
    g = lambda v: float(layer.activation_real(
        torch.tensor([[v, 0.0]]))[0, 0])
    v_do = 1.0
    g_do = g(v_do)
    # counterfactual truth: additive noise stays, X becomes 1.0
    y_cf = (slope * v_do + (y - slope * x)).astype(np.float32)
    a_cf = layer.activation_real(torch.from_numpy(np.stack(
        [np.full(n_units, v_do), y_cf], axis=1).astype(np.float32)))[:, 1]
    # rung-3: each unit keeps its own observed x and y (abduction is implicit)
    pred_cf = layer.intervene(a_obs, 0, g_do)[:, 1]
    # rung-2 / no-abduction baseline: population E[Y | do(X=1)] for every unit
    mean_a = layer.activation_real(torch.from_numpy(units)).mean(0)
    pred_pop = layer.intervene(mean_a.unsqueeze(0), 0, g_do)[0, 1]
    pred_pop_vec = torch.full_like(pred_cf, float(pred_pop))
    # observational association prediction: E[Y | X = x] (fails the unit noise)
    # y_hat = slope * x ; in activation units g(slope * x)
    y_obs_pred = (slope * x).astype(np.float32)
    a_obs_pred = layer.activation_real(torch.from_numpy(np.stack(
        [x, y_obs_pred], axis=1).astype(np.float32)))[:, 1]
    res = {
        "task": "counterfactual",
        "question": "X -> Y = 0.8 X + N(0, 0.3); do(X = 1) for each observed unit",
        "slope_learned_C_do_X_Y": float(layer.C_do_real[0, 1]),
        "mae_activation_true": float(torch.abs(a_cf - pred_cf).mean()),
        "mae_activation_rung2_population": float(torch.abs(a_cf - pred_pop_vec).mean()),
        "mae_activation_observational": float(torch.abs(a_cf - a_obs_pred).mean()),
        "calibration_g1": g(1.0),
    }
    return res


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main(seeds=(0, 1, 2), epochs=2):
    conf = confounding_scm()
    conf_queries = [(1, 2), (0, 2), (0, 1)]       # A->Y, Z->Y, Z->A
    conf_rows = run_binary_task(conf, conf_queries, seeds=seeds, epochs=epochs)

    chain = chain_scm()
    chain_queries = [(0, 1), (1, 2), (0, 2), (1, 0), (2, 1), (2, 0)]
    chain_rows = run_binary_task(chain, chain_queries, seeds=seeds, epochs=epochs)

    # --- explicit graph readout (CausalGraph) on the chain C_do
    layer = learn_neuron_new(chain, seed=seeds[0])
    g = layer.build_graph(use_do=True, threshold=0.1)
    graph_edges = []
    for (i, j, w, ph) in g.top_edges(k=12, by="weight"):
        if i == j:
            continue
        graph_edges.append({"from": chain.names[i], "to": chain.names[j],
                            "weight": round(float(w), 4),
                            "phase": round(float(ph), 4)})
    graph_edges.sort(key=lambda e: -e["weight"])

    all_rows = conf_rows + chain_rows
    result = {
        "confounding": summarize(conf_rows),
        "chain": summarize(chain_rows),
        "mae_all_queries": {
            "association": mae(all_rows, "association"),
            "neuron_old_self_intervention": mae(all_rows, "neuron_old"),
            "neuron_new_record_intervention": mae(all_rows, "neuron_new"),
        },
        "causal_graph_chain_C_do": graph_edges,
        "counterfactual": run_counterfactual(seed=seeds[0]),
        "seeds": list(seeds),
    }
    return result


def _fmt_table(rows):
    lines = [f"  {'query':<16} {'true':>7} {'assoc':>7} {'v0.2.6':>7} {'new':>7}"]
    for r in rows:
        lines.append(
            f"  {r['query']:<16} {r['true']:>7.3f} {r['association']:>7.3f}"
            f" {r['neuron_old']:>7.3f} {r['neuron_new']:>7.3f}")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "causal_rungs_results.json"))
    args = ap.parse_args()
    res = main(seeds=tuple(range(args.seeds)), epochs=args.epochs)
    print("CONFOUNDING (prob units; true do-effect)")
    print(_fmt_table(res["confounding"]))
    print("\nCHAIN")
    print(_fmt_table(res["chain"]))
    print("\nMAE over all queries:", json.dumps(res["mae_all_queries"], indent=2))
    print("\nCAUSAL GRAPH (chain, C_do, threshold 0.1):")
    for e in res["causal_graph_chain_C_do"]:
        print(f"  {e['from']} -> {e['to']}  weight {e['weight']:.3f}  phase {e['phase']:.3f}")
    print("\nCOUNTERFACTUAL:", json.dumps(res["counterfactual"], indent=2))
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(f"\nsaved {args.out}")
