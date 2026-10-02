"""
Explicit causal graph over a complex memory matrix.

Pearl's do-calculus is defined on a DAG of variables. This module
gives the memory matrix an explicit graph representation:

    Nodes:  feature indices 0..d-1
    Edges:  (i, j) exists if |C[i, j]| > threshold
            weight = |C[i, j]|        strength of influence
            phase  = angle(C[i, j])   temporal direction (LTP vs LTD)

Do-surgery removes all incoming edges to an intervened node, which is
the graph-level operation corresponding to an intervention.
"""

import torch


class CausalGraph:
    def __init__(self, threshold=0.01):
        self.threshold = threshold
        self.nodes = set()
        self.edges = {}   # (i, j) -> {"weight": float, "phase": float}

    # ── Construction ──────────────────────────────────────────
    def build_from_C(self, C):
        """Build graph from a complex matrix C ∈ ℂ^(d×d)."""
        with torch.no_grad():
            C = C.detach()
            mag = C.abs()
            phase = C.angle()
            d = C.shape[0]
            for i in range(d):
                for j in range(d):
                    if i == j:
                        continue
                    if mag[i, j].item() > self.threshold:
                        self.nodes.add(i)
                        self.nodes.add(j)
                        self.edges[(i, j)] = {
                            "weight": mag[i, j].item(),
                            "phase":  phase[i, j].item(),
                        }
        return self

    # ── Queries ───────────────────────────────────────────────
    def parents(self, j):
        """Feature indices with an edge into j."""
        return sorted({i for (i, dst) in self.edges if dst == j})

    def children(self, i):
        """Feature indices j with an edge out of i."""
        return sorted({j for (src, j) in self.edges if src == i})

    def edge_weight(self, i, j):
        return self.edges.get((i, j), {}).get("weight", 0.0)

    def edge_phase(self, i, j):
        return self.edges.get((i, j), {}).get("phase", 0.0)

    def top_edges(self, k=10, by="weight"):
        """Return the k strongest edges as (i, j, weight, phase) tuples."""
        items = [
            (i, j, e["weight"], e["phase"]) for (i, j), e in self.edges.items()
        ]
        items.sort(key=lambda t: t[2], reverse=True)
        return items[:k]

    def adjacency_matrix(self):
        """Dense [d, d] tensor of |C[i,j]| with zeros on the diagonal."""
        if not self.nodes:
            return torch.zeros(0, 0)
        d = max(self.nodes) + 1
        A = torch.zeros(d, d)
        for (i, j), e in self.edges.items():
            A[i, j] = e["weight"]
        return A

    # ── Graph surgery ─────────────────────────────────────────
    def do_surgery(self, i):
        """
        Return a new CausalGraph with all incoming edges to node i removed.
        This is the graph-level intervention do(i) — the node is
        disconnected from its parents.
        """
        new = CausalGraph(self.threshold)
        new.nodes = set(self.nodes)
        new.edges = {
            (src, dst): attr
            for (src, dst), attr in self.edges.items()
            if dst != i
        }
        return new

    # ── Summary ───────────────────────────────────────────────
    def summary(self):
        return {
            "num_nodes": len(self.nodes),
            "num_edges": len(self.edges),
            "avg_weight":
                sum(e["weight"] for e in self.edges.values())
                / max(len(self.edges), 1),
            "threshold": self.threshold,
        }

    def __repr__(self):
        s = self.summary()
        return (f"CausalGraph(nodes={s['num_nodes']}, "
                f"edges={s['num_edges']}, "
                f"avg_weight={s['avg_weight']:.4f})")