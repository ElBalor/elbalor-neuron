"""
Dense vs Elbàlor — the core comparison.

Two arms:
    Dense ReLU      — 2-layer MLP, per-task heads, no continual learning
    Elbàlor ArchD   — full continual learning neuron

Sequence: MNIST → FashionMNIST → SVHN → CIFAR-10 → CIFAR-100/10 (28×28 grayscale)

Optimizer: SGD momentum 0.9, lr=1e-2 throughout. No AdamW.
Plumbing:  per-task optimizer, thermal snapshot/restore, orthogonal projection.
p_min:     0.0 throughout — neurons freeze as they heat, from task 0.
attack_threshold: 1e-3 (graduated defense triggers on genuine attack only)

Causal telemetry (C_obs, C_do, C_struct, thermal state) captured for ArchD.
Dark Necromancer Graph rendered at the end.

Usage:
    python bench_dense_vs_elbalor.py --epochs 5 --device cuda --plot
"""

import argparse, gc, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

from elbalor import ArchD_MLP, project_gradients_orthogonal


TASKS = ["mnist", "fashionmnist", "svhn", "cifar10", "cifar100_10"]


# ─────────────────────────────────────────────────────────────
# Memory hygiene
# ─────────────────────────────────────────────────────────────
def cleanup(dev):
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def report_mem(dev, where=""):
    if dev.type == "cuda":
        a = torch.cuda.memory_allocated(dev) / 1e9
        r = torch.cuda.memory_reserved(dev) / 1e9
        print(f"    [mem{where}] alloc={a:.3f}GB res={r:.3f}GB", flush=True)


# ─────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────
def _to_flat(x, size=28):
    x = x.float().div_(255.)
    if x.dim() == 4 and x.shape[1] == 3:
        x = x.mean(dim=1, keepdim=True)
    if x.shape[-1] != size or x.shape[-2] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear",
                          align_corners=False)
    return x.view(x.size(0), -1)


def load_task(name, root, train):
    split = "train" if train else "test"
    if name == "mnist":
        ds = datasets.MNIST(root, train=train, download=True)
        x, y = ds.data.unsqueeze(1).float(), ds.targets.long()
    elif name == "fashionmnist":
        ds = datasets.FashionMNIST(root, train=train, download=True)
        x, y = ds.data.unsqueeze(1).float(), ds.targets.long()
    elif name == "svhn":
        ds = datasets.SVHN(root, split=split, download=True)
        x, y = torch.from_numpy(ds.data), torch.from_numpy(ds.labels).long()
    elif name == "cifar10":
        ds = datasets.CIFAR10(root, train=train, download=True)
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2)
        y = torch.tensor(ds.targets).long()
    elif name == "cifar100_10":
        ds = datasets.CIFAR100(root, train=train, download=True)
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2)
        y = torch.tensor(ds.targets).long()
        y = torch.tensor([c // 10 for c in y.tolist()]).long()
    else:
        raise ValueError(name)
    return _to_flat(x), y


def loader(x, y, bs, shuffle):
    g = torch.Generator().manual_seed(0)
    return DataLoader(TensorDataset(x, y), batch_size=bs,
                      shuffle=shuffle, generator=g)


# ─────────────────────────────────────────────────────────────
# Telemetry
# ─────────────────────────────────────────────────────────────
class Telemetry:
    def __init__(self, arm_name):
        self.arm_name = arm_name
        self.records = []

    def log_archd(self, model, task_idx, task_name):
        s = model.causal_stats()
        fc1, fc2 = model.fc1, model.fc2
        p1 = torch.clamp(1.0 - torch.tanh(fc1.thermal_mag / fc1.tau_freeze),
                         min=fc1.p_min)
        p2 = torch.clamp(1.0 - torch.tanh(fc2.thermal_mag / fc2.tau_freeze),
                         min=fc2.p_min)
        self.records.append({
            "task_idx": task_idx, "task_name": task_name,
            "C_obs": s["C_obs"], "C_do": s["C_do"], "C_struct": s["C_struct"],
            "thermal_mean": (fc1.thermal_mag.mean().item()
                             + fc2.thermal_mag.mean().item()) / 2,
            "thermal_max": max(fc1.thermal_mag.max().item(),
                               fc2.thermal_mag.max().item()),
            "phase_mem_norm": (fc1.phase_mem.norm().item()
                               + fc2.phase_mem.norm().item()),
            "freeze_frac": 1.0 - ((p1.mean().item() + p2.mean().item()) / 2),
        })

    def log_generic(self, task_idx, task_name):
        self.records.append({
            "task_idx": task_idx, "task_name": task_name,
            "C_obs": 0.0, "C_do": 0.0, "C_struct": 0.0,
            "thermal_mean": 0.0, "thermal_max": 0.0,
            "phase_mem_norm": 0.0, "freeze_frac": 0.0,
        })

    def print_table(self):
        if not any(r["C_obs"] > 0 for r in self.records):
            return
        print(f"\n  Telemetry — {self.arm_name}:")
        print(f"    {'Task':<14} {'C_obs':>10} {'C_do':>10} "
              f"{'C_struct':>10} {'T_mean':>8} {'T_max':>8} "
              f"{'phase_mem':>10} {'frozen%':>8}")
        for r in self.records:
            print(f"    {r['task_name']:<14} "
                  f"{r['C_obs']:>10.4e} {r['C_do']:>10.4e} "
                  f"{r['C_struct']:>10.4e} {r['thermal_mean']:>8.3f} "
                  f"{r['thermal_max']:>8.3f} {r['phase_mem_norm']:>10.3f} "
                  f"{r['freeze_frac']*100:>7.1f}%")


# ─────────────────────────────────────────────────────────────
# Dense baseline
# ─────────────────────────────────────────────────────────────
class DenseMLP(nn.Module):
    def __init__(self, in_dim=784, hidden=(256, 256), out_dim=10, num_tasks=5):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden[0])
        self.fc2 = nn.Linear(hidden[0], hidden[1])
        self.heads = nn.ModuleList([
            nn.Linear(hidden[1], out_dim) for _ in range(num_tasks)
        ])

    def forward(self, x, task_idx=0):
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.heads[task_idx](h)

    def get_task_parameters(self, t):
        return [*self.fc1.parameters(), *self.fc2.parameters(),
                *self.heads[t].parameters()]

    def apply_therma_updates(self): pass
    def commit_domain(self): pass
    def snapshot(self): return {}
    def restore(self, s): pass
    def causal_stats(self): return {"C_obs": 0.0, "C_do": 0.0, "C_struct": 0.0}


# ─────────────────────────────────────────────────────────────
# Train / eval
# ─────────────────────────────────────────────────────────────
def train_task(model, task_idx, tr_loader, epochs, dev, lr,
               use_proj, use_necro):
    """SGD momentum throughout. No AdamW."""
    params = model.get_task_parameters(task_idx)
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9)

    model.train()
    t0 = time.time()
    for ep in range(epochs):
        run, n = 0.0, 0
        for xb, yb in tr_loader:
            xb = xb.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb, task_idx), yb)
            loss.backward()
            if use_proj and use_necro:
                project_gradients_orthogonal(model)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            model.apply_therma_updates()
            run += loss.item(); n += 1
        print(f"    epoch {ep+1}/{epochs}  loss={run/n:.4f}  "
              f"({time.time()-t0:.0f}s)", flush=True)
        cleanup(dev)
        report_mem(dev, f" ep{ep+1}")

    del opt
    cleanup(dev)


@torch.no_grad()
def evaluate(model, loader_, task_idx, dev, snap=None):
    model.eval()
    cur = None
    if snap is not None and snap:
        cur = model.snapshot()
        model.restore(snap)
    correct, total = 0, 0
    for xb, yb in loader_:
        xb = xb.to(dev, non_blocking=True)
        yb = yb.to(dev, non_blocking=True)
        correct += (model(xb, task_idx).argmax(1) == yb).sum().item()
        total += yb.numel()
    if cur is not None:
        model.restore(cur)
    model.train()
    return correct / max(total, 1)


def run_arm(name, build_model, epochs, bs, dev, task_data, use_necro, lr=1e-2):
    print("\n" + "=" * 60)
    print(f"MODEL: {name}")
    print("=" * 60)

    cleanup(dev)
    torch.manual_seed(0); np.random.seed(0)

    model = build_model().to(dev)
    n_tasks = len(task_data)
    acc = np.zeros((n_tasks, n_tasks))
    snaps = [None] * n_tasks
    tele = Telemetry(name)

    for t in range(n_tasks):
        tr, te = task_data[t]
        if use_necro:
            model.set_p_min(0.0)          # no switch, freeze from Task 0

        print(f"[Task {t}: {TASKS[t]}]")
        train_task(model, t, loader(*tr, bs, True), epochs, dev,
                   lr, True, use_necro)
        model.commit_domain()

        if use_necro:
            snaps[t] = model.snapshot()
            tele.log_archd(model, t, TASKS[t])
        else:
            tele.log_generic(t, TASKS[t])

        for prev in range(t + 1):
            _, te_prev = task_data[prev]
            snap = snaps[prev] if use_necro else None
            acc[prev, t] = evaluate(model, loader(*te_prev, 512, False),
                                    prev, dev, snap)
        print(f"    accuracies after T{t}: " +
              " ".join(f"T{i}={acc[i, t]:.4f}" for i in range(t + 1)))

    forgetting = np.mean([acc[i, n_tasks - 1] - acc[i, i]
                          for i in range(n_tasks - 1)]) * -1
    avg_final = np.mean([acc[i, n_tasks - 1] for i in range(n_tasks)])

    print(f"\n--- {name} ---")
    print("Final accuracy matrix (row = task, col = after task):")
    for i in range(n_tasks):
        print("  " + " ".join(f"{acc[i, j]:.4f}" for j in range(n_tasks)))
    print(f"  Mean forgetting: {forgetting:.4f}")
    print(f"  Avg final acc  : {avg_final:.4f}")
    tele.print_table()

    del model
    cleanup(dev)

    return forgetting, avg_final, acc, tele


# ─────────────────────────────────────────────────────────────
# Dark Necromancer Graph
# ─────────────────────────────────────────────────────────────
def dark_necromancer_graph(results, telemetries,
                            out_path="dark_necromancer.png"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[plot] matplotlib not installed. pip install matplotlib")
        return

    BG, FG, GRID = "#0a0f1c", "#d8e0f0", "#1f2d40"
    COLORS = {"dense": "#8b95a5", "archd": "#7fd8a8"}
    LABELS = {"dense": "Dense ReLU", "archd": "Elbàlor ArchD"}

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor=BG)
    for ax in axes.ravel():
        ax.set_facecolor(BG)
        ax.tick_params(colors=FG)
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.grid(True, color=GRID, alpha=0.4)

    n_tasks = len(TASKS)

    # Panel 1 — forgetting curve
    ax = axes[0, 0]
    for key, r in results.items():
        ax.plot(range(n_tasks), r["acc_matrix"][0, :], marker="o",
                color=COLORS[key], label=LABELS[key], linewidth=2)
    ax.set_xlabel("After task", color=FG)
    ax.set_ylabel("Task 0 accuracy (MNIST)", color=FG)
    ax.set_title("Forgetting curve — Task 0", color=FG, fontsize=13)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=FG)
    ax.set_ylim(0, 1)

    # Panel 2 — final retention per task
    ax = axes[0, 1]
    keys = list(results.keys())
    width = 0.35
    for i, key in enumerate(keys):
        final = results[key]["acc_matrix"][:, -1]
        x = np.arange(n_tasks) + (i - len(keys) / 2) * width + width / 2
        ax.bar(x, final, width=width, color=COLORS[key], label=LABELS[key])
    ax.set_xticks(range(n_tasks))
    ax.set_xticklabels(TASKS, rotation=20, color=FG)
    ax.set_ylabel("Accuracy after full sequence", color=FG)
    ax.set_title("Final retention by task", color=FG, fontsize=13)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=FG)
    ax.set_ylim(0, 1)

    # Panel 3 — causal memory growth (ArchD only)
    ax = axes[1, 0]
    tele = telemetries.get("archd")
    if tele and tele.records:
        cobs = [r["C_obs"] for r in tele.records]
        cdo = [r["C_do"] for r in tele.records]
        cstr = [max(r["C_struct"], 1e-12) for r in tele.records]
        ax.semilogy(range(n_tasks), cobs, marker="o",
                    color="#6b93c7", label="C_obs", linewidth=2)
        ax.semilogy(range(n_tasks), cdo, marker="s",
                    color="#f4a261", label="C_do", linewidth=2)
        ax.semilogy(range(n_tasks), cstr, marker="^",
                    color="#c1121f", label="C_struct", linewidth=2)
        ax.set_xlabel("After task", color=FG)
        ax.set_ylabel("Memory norm (log)", color=FG)
        ax.set_title("Causal memory growth — Elbàlor", color=FG, fontsize=13)
        ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=FG)
    else:
        ax.text(0.5, 0.5, "no telemetry", color=FG, ha="center", va="center")
        ax.set_title("Causal memory growth", color=FG, fontsize=13)

    # Panel 4 — thermal evolution (ArchD only)
    ax = axes[1, 1]
    if tele and tele.records:
        tmean = [r["thermal_mean"] for r in tele.records]
        tmax = [r["thermal_max"] for r in tele.records]
        frozen = [r["freeze_frac"] * 100 for r in tele.records]
        ax.plot(range(n_tasks), tmean, marker="o",
                color="#7fd8a8", label="thermal mean", linewidth=2)
        ax.plot(range(n_tasks), tmax, marker="s",
                color="#f4a261", label="thermal max", linewidth=2)
        ax2 = ax.twinx()
        ax2.bar(range(n_tasks), frozen, alpha=0.25,
                color="#6b93c7", label="frozen %")
        ax2.set_ylabel("Frozen fraction %", color="#6b93c7")
        ax2.tick_params(colors=FG)
        ax2.set_ylim(0, 100)
        ax.set_xlabel("After task", color=FG)
        ax.set_ylabel("Thermal state", color=FG)
        ax.set_title("Thermal evolution — Elbàlor", color=FG, fontsize=13)
        ax.legend(loc="upper left", facecolor=BG, edgecolor=GRID, labelcolor=FG)
    else:
        ax.text(0.5, 0.5, "no telemetry", color=FG, ha="center", va="center")
        ax.set_title("Thermal evolution", color=FG, fontsize=13)

    fig.suptitle("Dark Necromancer Graph — Dense vs Elbàlor",
                 color=FG, fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=140, facecolor=BG)
    print(f"\n[plot] saved -> {out_path}")


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--data-root",
                    default=os.path.join(os.path.dirname(__file__), "data"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()

    if a.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(a.device)
    print(f"device: {dev}")
    if dev.type == "cuda":
        print(f"  gpu: {torch.cuda.get_device_name(0)}")
        print(f"  mem: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    os.makedirs(a.data_root, exist_ok=True)
    task_data = []
    for name in TASKS:
        print(f"loading {name}...")
        tr = load_task(name, a.data_root, True)
        te = load_task(name, a.data_root, False)
        task_data.append((tr, te))
        print(f"  train={tr[0].shape}  test={te[0].shape}")

    results = {}
    telemetries = {}

    # ── Dense ──
    f, avg, acc_mat, tele = run_arm(
        "Dense ReLU",
        lambda: DenseMLP(784, (256, 256), 10, len(TASKS)),
        a.epochs, a.batch_size, dev, task_data,
        use_necro=False, lr=a.lr,
    )
    results["dense"] = {"label": "Dense ReLU", "forgetting": f,
                        "avg_final": avg, "acc_matrix": acc_mat}
    telemetries["dense"] = tele

    # ── Elbàlor ──
    print("\n### Elbàlor: SGD momentum, p_min=0.0 throughout, "
          "attack_threshold=1e-3 ###")
    f, avg, acc_mat, tele = run_arm(
        "Elbàlor ArchD",
        lambda: ArchD_MLP(
            784, (256, 256), 10,
            num_tasks=len(TASKS),
            task_bias_mode="fixed",
            attack_threshold=1e-3,
        ),
        a.epochs, a.batch_size, dev, task_data,
        use_necro=True, lr=a.lr,
    )
    results["archd"] = {"label": "Elbàlor ArchD", "forgetting": f,
                        "avg_final": avg, "acc_matrix": acc_mat}
    telemetries["archd"] = tele

    print("\n" + "=" * 60)
    print("FINAL SUMMARY — Dense vs Elbàlor")
    print("=" * 60)
    print(f"{'Model':<22} {'Forget':>10} {'Avg final':>12}")
    for k in ["dense", "archd"]:
        r = results[k]
        print(f"{r['label']:<22} {r['forgetting']:>10.4f} "
              f"{r['avg_final']:>12.4f}")

    if a.plot:
        dark_necromancer_graph(results, telemetries)