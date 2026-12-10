"""
Quick two-task benchmark: MNIST → FashionMNIST.

Confirms the full training pipeline works with the AdamW→SGD optimizer
schedule before committing to the five-task run.

    Task 0: AdamW, p_min=1.0, orthogonal projection ON
    Task 1: SGD momentum, p_min=0.0, orthogonal projection ON

Baselines: Dense ReLU, ArchD (Graduated).

Usage:
    python bench_quick.py --epochs 5 --device cuda
"""

import argparse, os, struct, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from elbalor import ArchD_MLP, project_gradients_orthogonal


# ─────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────
DATA_DIR = os.environ.get(
    "NECRO_BENCH_DATA",
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "Edge-Of-Chaos", "data"),
)


def load_idx(path):
    with open(path, "rb") as f:
        _, _, ndim = struct.unpack(">HBB", f.read(4))
        shape = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(shape)


def load_dataset(name, root):
    folder = {"mnist": "MNIST", "fashionmnist": "FashionMNIST"}[name.lower()]
    d = os.path.join(root, folder, "raw")
    xtr = load_idx(os.path.join(d, "train-images-idx3-ubyte"))
    ytr = load_idx(os.path.join(d, "train-labels-idx1-ubyte"))
    xte = load_idx(os.path.join(d, "t10k-images-idx3-ubyte"))
    yte = load_idx(os.path.join(d, "t10k-labels-idx1-ubyte"))
    xtr = torch.from_numpy(xtr.copy()).float().div_(255.).view(-1, 784)
    xte = torch.from_numpy(xte.copy()).float().div_(255.).view(-1, 784)
    ytr = torch.from_numpy(ytr.copy()).long()
    yte = torch.from_numpy(yte.copy()).long()
    return (xtr, ytr), (xte, yte)


def loader(x, y, bs, shuffle):
    g = torch.Generator().manual_seed(0)
    return DataLoader(TensorDataset(x, y), batch_size=bs,
                      shuffle=shuffle, generator=g)


# ─────────────────────────────────────────────────────────────
# Dense baseline
# ─────────────────────────────────────────────────────────────
class DenseMLP(nn.Module):
    def __init__(self, in_dim=784, hidden=(256, 256), out_dim=10, num_tasks=2):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden[0])
        self.fc2 = nn.Linear(hidden[0], hidden[1])
        self.heads = nn.ModuleList([nn.Linear(hidden[1], out_dim) for _ in range(num_tasks)])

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


# ─────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────
def train_task(model, task_idx, tr_loader, epochs, dev, opt_kind,
               lr, use_proj, use_necro):
    params = model.get_task_parameters(task_idx)
    if opt_kind == "adamw":
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    else:
        opt = torch.optim.SGD(params, lr=lr, momentum=0.9)

    model.train()
    t0 = time.time()
    for ep in range(epochs):
        run, n = 0.0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb, task_idx), yb)
            loss.backward()
            if use_proj and use_necro:
                project_gradients_orthogonal(model)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            model.apply_therma_updates()
            run += loss.item(); n += 1
        print(f"    epoch {ep+1}/{epochs}  loss={run/n:.4f}  ({time.time()-t0:.0f}s)", flush=True)


@torch.no_grad()
def evaluate(model, loader_, task_idx, dev, snap=None):
    model.eval()
    cur = None
    if snap is not None and snap:
        cur = model.snapshot()
        model.restore(snap)
    correct, total = 0, 0
    for xb, yb in loader_:
        xb, yb = xb.to(dev), yb.to(dev)
        correct += (model(xb, task_idx).argmax(1) == yb).sum().item()
        total += yb.numel()
    if cur is not None:
        model.restore(cur)
    model.train()
    return correct / max(total, 1)


# ─────────────────────────────────────────────────────────────
# Run one model
# ─────────────────────────────────────────────────────────────
def run(name, build_model, epochs, bs, dev, task_loaders, use_necro):
    print("\n" + "=" * 60)
    print(f"MODEL: {name}")
    print("=" * 60)
    torch.manual_seed(0); np.random.seed(0)

    model = build_model().to(dev)
    (tr0, te0), (tr1, te1) = task_loaders

    # Task 0: AdamW, p_min=1.0
    if use_necro:
        model.set_p_min(1.0)
    print("[Task 0: MNIST]")
    train_task(model, 0, loader(*tr0, bs, True), epochs, dev,
               "adamw", 3e-4, use_proj=True, use_necro=use_necro)
    model.commit_domain()
    snap0 = model.snapshot() if use_necro else None
    acc00 = evaluate(model, loader(*te0, 512, False), 0, dev, snap0)
    print(f"  T0 after T0: {acc00:.4f}")

    # Task 1: SGD, p_min=0.0
    if use_necro:
        model.set_p_min(0.0)
    print("[Task 1: FashionMNIST]")
    train_task(model, 1, loader(*tr1, bs, True), epochs, dev,
               "sgd", 1e-2, use_proj=True, use_necro=use_necro)
    model.commit_domain()

    acc01 = evaluate(model, loader(*te0, 512, False), 0, dev, snap0)
    acc11 = evaluate(model, loader(*te1, 512, False), 1, dev)
    print(f"  T0 after T1: {acc01:.4f}")
    print(f"  T1 after T1: {acc11:.4f}")

    forget = acc00 - acc01
    avg = (acc01 + acc11) / 2
    print(f"\n--- {name} ---")
    print(f"  Forgetting : {forget:.4f}")
    print(f"  Avg accuracy: {avg:.4f}")
    return forget, avg, (acc00, acc01, acc11)


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--data-root", default=DATA_DIR)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    if a.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(a.device)
    print(f"device: {dev}")

    mnist_tr, mnist_te = load_dataset("mnist", a.data_root)
    fash_tr, fash_te = load_dataset("fashionmnist", a.data_root)
    task_loaders = ((mnist_tr, mnist_te), (fash_tr, fash_te))

    results = {}

    results["dense"] = run(
        "Dense ReLU",
        lambda: DenseMLP(784, (256, 256), 10, 2),
        a.epochs, a.batch_size, dev, task_loaders, use_necro=False,
    )

    results["archd"] = run(
        "ArchD (Graduated)",
        lambda: ArchD_MLP(784, (256, 256), 10, num_tasks=2,
                          task_bias_mode="fixed"),
        a.epochs, a.batch_size, dev, task_loaders, use_necro=True,
    )

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Model':<25} {'Forget':>10} {'Avg':>10}")
    for k, (f, avg, _) in results.items():
        print(f"{k:<25} {f:>10.4f} {avg:>10.4f}")