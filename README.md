# Elbàlor Neuron

[![PyPI](https://img.shields.io/badge/pip%20install-elbalor--neuron-blue)](https://pypi.org/project/elbalor-neuron/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23370897.svg)](https://doi.org/10.5281/zenodo.23370897)

**The Elbàlor Neuron** complex metabolic activation for lifelong learning with phase-space conservation, orthogonal weight freezing, Complex-STDP memory, and Pearl rungs 1–3 causality.

**Paper on Zenodo:** [doi.org/10.5281/zenodo.23370897](https://doi.org/10.5281/zenodo.23370897)

**The Elbàlor Neuron** — complex metabolic activation for lifelong learning with
phase-space conservation, orthogonal weight freezing, Complex-STDP memory, and
Pearl rungs 1–3 causality.

Continual learning with near-zero forgetting and no replay, no EWC, no external
regularisers. True inference-time continual learning: the base skeleton stays
frozen, the memory layer keeps learning.

> **Heat does not kill the signal. It redirects it.**

## Install

```bash
pip install elbalor-neuron
```

```python
import elbalor            # the import name is `elbalor`
```

> **Note on the name.** Earlier versions of this project were imported as
> `necro`. That module name is now shipped as `elbalor`, because an unrelated
> package already owns `necro` on PyPI and the two cannot coexist in one
> environment. The migration is one line:
> `from necro import X` → `from elbalor import X`. Nothing else changed.

Requires Python ≥ 3.9, PyTorch ≥ 2.0.

## Results

| Benchmark | Forgetting | Final Accuracy |
|---|---|---|
| Cross-dataset MLP (no STDP) | **0.0002** | 0.5183 |
| Cross-dataset CNN | **0.0128** | 0.5868 |
| Cross-dataset MLP + STDP (live) | **<0.02** | tracking |

Beats Dense, EWC, SI, and SiLU CNN in both metrics.

## Quick start

```python
import torch
from elbalor import ArchD_MLP

model = ArchD_MLP(input_dim=784, hidden_dims=(256, 256),
                  output_dim=10, num_tasks=5)

# Per-task optimizer (mandatory — see paper §5.1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

for x, y, task_idx in loader:
    optimizer.zero_grad()
    loss = torch.nn.functional.cross_entropy(model(x, task_idx), y)
    loss.backward()
    optimizer.step()
```

## What's inside

| Class | What it is |
|---|---|
| `NecroComplexActivation` | the metabolic activation and its Wirtinger backward |
| `NecroComplexLinear` | complex linear layer |
| `PhaseReserveLinear` | Architecture A — local phase reserve |
| `PhaseMemoryLinear` | Architecture B — global phase memory matrix |
| `PerNeuronSTDPLinear` | Architecture C — timing-based STDP |
| `ArchD_STDP_Linear` | Architecture D — anti-rupture, Complex-STDP, Pearl rungs 1–3 |
| `ArchD_Conv2d` | Architecture D — spatial (per-channel-per-position) version |
| `ArchD_MLP` | full MLP wrapper with per-task heads |
| `CausalGraph` | explicit DAG over `C_obs` / `C_do` |
| `ALSGate` | Adaptive Leaky Spiking on `|z|`, phase-preserving |
| `ElbalorNeuron` | QSA-shaped front end around `ArchD_STDP_Linear` |
| `GradientReserve` | direction-preserving store for the refused gradient |

## The three rungs

Everything the neuron *thinks* lives in three complex memory matrices — which is
why "understand its own architecture" is a real claim here: the self-model is
stored in the same matrices it reasons with.

| Matrix | Rung | Meaning |
|---|---|---|
| `C_obs` | 1 | observational association, `P(j | i)` |
| `C_do` | 2 | interventional effect, `P(j | do(i))` |
| `C_struct` | 3 | cross-domain invariant mechanisms |

Rung 3 is Pearl's abduction–action–prediction:
`U = y_obs − f_obs(a_obs)`, then `y_cf = f_do(a_do) + U`.

### Directed causal memory from real experiments (0.2.7)

The self-intervention write inside `forward` is a symmetric rank-1 Hebbian
update: its real part cannot tell cause from effect, and on a controlled
benchmark it scored worse than plain association (MAE 0.556 vs 0.444).
0.2.7 adds the path that works: record a real experiment and read the
directed total effect back.

```python
layer.record_intervention(x_obs, x_do, feature)   # do(feature = value)
layer.intervene(activation_real, feature, value)  # rung 2 / rung 3 readout
layer.override_belief(feature, target, value)     # a do_test won
layer.forget_belief(feature, target=None)         # erase a wrong belief
snap = layer.causal_snapshot()                    # before a risky experiment
layer.restore_causal(snap)                        # rollback
```

`record_intervention` writes `C_do[feature, :] = d E[m | do(feature)] / d E[m_feature]`
(diagonal 1, non-descendants 0). `intervene` reads it as
`m + (value - m_feature) * C_do[feature]`: with observed units that is the
rung-3 counterfactual, with observational means it is the rung-2 average.
`CausalGraph` (`build_graph(use_do=True)`) now shows real direction from the
row/column asymmetry. The same methods are exposed on `ElbalorNeuron` (the
QSA-shaped wrapper) and pass through to its core; `graph(use_do=True)` there
too.

Benchmark (`benchmarks/bench_causal_rungs.py`, 5 seeds, 4 epochs, 3 binary
queries x 2 tasks + counterfactual):

| arm | MAE over 9 do-queries |
|---|---|
| association baseline | 0.444 |
| neuron 0.2.6 self-intervention | 0.556 |
| neuron 0.2.7 `record_intervention` | **0.008** |

Chain graph from `C_do`: `X -> Y`, `X -> M`, `Y -> M` at weight 1.000, no
reverse edges. Counterfactual (`X -> Y = 0.8 X + N(0, 0.3)`): activation MAE
0.044 vs 0.227 for the population do-prediction and 0.799 for the
observational prediction. The old self-intervention path is unchanged.

## The ALS gate

Adaptive Leaky Spiking on the complex magnitude. A neuron that fires often raises
its own threshold — the sparsity contract — while leaving phase untouched, so
QSA's `|<q|k>|²` readout is unaffected by how sparse the layer is.

```python
from elbalor import ElbalorNeuron

neuron = ElbalorNeuron(d_model=512, spike_threshold=0.6, leak=0.1)
out = neuron(x)                     # (B, T, d_model) real
out, spikes = neuron(x, return_spikes=True)

print(neuron.describe())            # rung weights, spike rate, graph summary
graph = neuron.graph(threshold=0.01)
```

## Where the refused gradient goes

ArchD splits every incoming gradient into an accepted part (`g·p`, which reaches
the weight) and a blocked part (`g·(1−p)`, which does not). `phase_mem` already
consumes the blocked **magnitude** — one scalar per feature. That is enough to
move a phase, but it cannot tell a reversal from a repeat: `+0.7` and `−0.7` have
the same magnitude and opposite meaning.

`GradientReserve` keeps the **vector**, with direction and mass in separate
channels so decay bleeds off energy without smearing the direction:

```
v ← φ·v + (1−φ)·Σ_t blocked        direction carrier
m ← φ·m + (1−φ)·|Σ_t blocked|      mass carrier
```

```python
from elbalor import GradientReserve

reserve = GradientReserve.from_layer(layer)       # sizes itself from the layer
reserve.accumulate(grad, p=layer_permeability)    # the same split ArchD used

reserve.direction()        # unit vector — what was refused, not how much
reserve.delta_C()          # (small_dim, small_dim), ready for _update_C_do
reserve.release_into(layer)  # writes C_do, then empties itself
```

The release is
`dC = mean(m) · (u·1ᵀ + 1·uᵀ)/2` with `u = normalize(Pᵀ·v̂)` and `P`
semi-orthogonal, so it is an isometry onto the compressed subspace. Note the
deliberate absence of `u·uᵀ`: an outer product of a vector with itself is
sign-blind (`u·uᵀ == (−u)(−u)ᵀ`), so a refused gradient and its exact opposite
would write the same matrix. The two-term form is linear in `u`, so reversing the
refusal reverses the update.

It lands in `C_do` — the interventional matrix — never in `weight`. The frozen
base stays frozen, and the refused gradient becomes an association the neuron
can act on instead of a number that gets thrown away. `phase_mem`, `C_obs`,
`C_struct` and the thermal state are untouched: they are separate states and
stay that way.

### The conservative complex reserve (0.2.2)

`GradientReserve` keeps a *real* direction and releases into `C_do`. It does not
preserve the blocked gradient's complex phase, and it does not return learning
to the weights. `ElbalorGradientReserve` does both, in the complex field:

```
G_t = G_parallel + G_blocked
R_t <- decay * R_{t-1} + G_blocked        cfloat, sign and phase intact
G_t = G_parallel + alpha * T(R_t)         alpha = release_rate
```

```python
from elbalor import (ElbalorGradientReserve, unitary_transport,
                     project_gradients_orthogonal_with_reserve)

reserves = {name: ElbalorGradientReserve.from_parameter(p)
            for name, p in model.named_parameters()
            if p.is_complex() and p.dim() >= 2}

blocked = project_gradients_orthogonal_with_reserve(model, reserve=reserves)
# the gradients reaching the optimizer are bit-identical to ArchD's own
# projection; the stripped part is now kept instead of discarded

r = reserves["fc1.weight"]
released = r.release(*unitary_transport(r.reserve.shape[0]))
```

Two transport laws, two different invariants — pick by what must survive:

| transport | preserves | debit |
|---|---|---|
| `unitary_transport(n)` | `\|R\|` with `U^H U = I` | `U^H(released)` |
| `conservative_transport(n)` | `1^T R` with `1^T P = 1^T` | identity |

`P` is column-stochastic and not invertible, so its debit is the identity:
because `1^T P R = 1^T R`, removing the released amount *is* the conserved
amount. Debiting `P^T` would silently destroy the sum.

Four states stay separate: `reserve`, `phase_memory`, `thermal_state`, `weight`.
The phase summary in `accumulate()` is deliberately *not* the reserve — an angle
is not a conserved quantity, and it is never a stand-in for the gradient.

### Closing the loop: momentum, weight decay, optimizer state (0.2.3)

`release()` hands back the transported amount; `inject_reserve_release()` puts
it into the training step. It adds to `param.grad` and never writes
`param.data`, so momentum, weight decay, clipping and every other piece of
optimizer state see the release as ordinary gradient — counted once, by the
optimizer that owns it.

```python
optimizer.zero_grad()
loss = criterion(model(x), y)
loss.backward()

project_gradients_orthogonal_with_reserve(model, reserves)          # capture
inject_reserve_release(model, reserves, *unitary_transport(n))      # release

optimizer.step()
```

Two invariants are enforced here rather than assumed:

1. `project_to_tangent()` sends the release through the legal complement of
each weight row — the same split that refused it — so the constraint that
blocked the signal still holds after it is returned.
2. the reserve is debited by the dual amount, so a signal is never both applied
and kept.

`release_rate=0` reproduces the no-reserve step bit-for-bit (checked against an
identical control run). Injection touches **gradients only**: `phase_mem`,
`C_obs`, `C_do`, `C_struct` and the thermal state are byte-identical before and
after it, on a real `ArchD_MLP`, inside the suite.

Existing behaviour is unchanged unless you construct a reserve and pass it in.

## Inference-time API

```python
model = ArchD_MLP(
    input_dim=784, hidden_dims=(256, 256),
    output_dim=10,
    num_tasks=None,
    task_bias_mode="emergent",
    inference_learning=True,
)

model.eval()
for x in user_stream:
    out = model(x)                  # no task_idx needed
    model.apply_therma_updates()    # memory writes continue

# Counterfactual query (rung 3)
cf = model.fc1.counterfactual_query(
    a_observed, y_observed,
    intervention_idx=[0, 1],
    intervention_value=0.0,
)

# Explicit causal graph
graphs = model.build_graph(threshold=1e-3)
print(graphs["fc1"].summary())
```

## Tests

```bash
python -m pytest tests/ -q      # 119 tests
```

Across eight files: Wirtinger backward correctness, permeability mask behaviour,
thermal freeze, graduated defence, LTP/LTD phase interference, observational vs
interventional memory separation, rung-3 counterfactual, explicit graph
operations, inference-time continual learning, the three plumbing mechanisms —
plus the 0.2.0 additions: the ALS gate leaving every channel argument untouched,
its surrogate passing gradient, its threshold adapting, `ElbalorNeuron` staying
read-only in eval, the reserve keeping a direction rather than a norm and
carrying its sign through release, and `release_into` writing `C_do` while
leaving `phase_mem` alone.

The 0.2.2 reserve adds nine invariants, each checked in isolation: exact
bit-for-bit retention at `decay=1`; sign and phase surviving a reversal;
`phase_memory` provably unable to alter the reserve; `U` preserving the
Frobenius norm; `P` preserving the column sums; identity release debiting
exactly what it returns; adjoint release conserving the transported signal;
the projection staying bit-identical with and without a reserve; and the
captured component being exactly the `proj*W` that used to be discarded.

0.2.3 adds the integration invariants: the tangent projection leaving the
constraint intact, the release reaching the optimizer through momentum while
staying legal, `release_rate=0` matching a no-reserve control exactly, and the
full capture-release-step cycle on `ArchD_MLP` modifying nothing but gradients.

## Citation

```bibtex
@misc{yaka2026elbalor,
    title  = {The Elbàlor Neuron: A Metabolic Complex Activation for
              Lifelong Learning with Phase-Space Conservation,
              Orthogonal Weight Freezing, and Complex-STDP Memory},
    author = {Yaka, Eric and {Elbàlor, The Digital Necromancer}},
    year   = {2026},
    doi    = {10.5281/zenodo.23370897},
    url    = {https://doi.org/10.5281/zenodo.23370897}
}
```

## License

MIT © Eric Yaka (Elbàlor, The Digital Necromancer)

## Graft helper (0.2.10)

`elbalor` now ships a helper to bolt `ArchD_MLP` onto a frozen decoder
model as an additive residual branch, mirroring how Phantom Gate and the
complex QSA graft attach (top N layers, small init, params saved
separately). The architecture itself is unchanged; this is glue.

```python
from elbalor import (apply_archd_mlp_branch, save_archd_branch,
                    load_archd_branch, archd_param_report)

branches = apply_archd_mlp_branch(model, num_upper_layers=4)
print(archd_param_report(branches))

save_archd_branch(branches, "merged/")
branches = load_archd_branch(model, "merged/")
```

The branch is not a child of `model`, so add its parameters to the
optimizer by hand, and call `branch.train(model.training)` when the model
mode changes (the helper does this inside the forward hook).

## Half precision (0.2.11)

ArchD now runs safely under mixed precision (fp16/bf16): the complex core
input is cast to float32 complex before the matmul, and `C_proj_in`,
`C_proj_out`, the heads, and **all state buffers** (`thermal_mag`,
`C_real`, `C_do_real`, `phase_mem`, etc.) stay in float32. The complex
state itself was already protected by `ComplexStateModule`. No architecture
change.

```python
# works on T4 (fp16) and Ampere+ (bf16)
model.half()
br = apply_archd_mlp_branch(model, num_upper_layers=4)
```

## Published packages

Five packages make up the stack: `necrograft`, `mirror-dimension`,
`qsa-attention`, `elbalor-neuron`, `phantom-gate`. Jervis and Nematron
are models, not packages.

## Forward-time counterfactual (0.2.14)

Rung 3 now runs inside the neuron's own `forward()`. On each learning forward
(training, or eval when `inference_learning` is on), `ArchD_STDP_Linear` does
Pearl's three steps on the activation that just flowed through it:

1. Abduction: residual `U = y_obs - f_obs(a_obs)` from `C_obs`.
2. Action: `do(feature = value)` on the most active unit.
3. Prediction: `y_cf = f_do(a_do) + U` from `C_do`.

The counterfactual error is written into `C_do` (and `C_struct` via the domain
commit). A strong relative error overrides the strongest belief row toward the
measured direction. The work uses only the small memory subspace and the
existing projections: no second full-width projection and no autograd graph, so
activation memory stays flat. `auto_counterfactual=False` turns it off.
