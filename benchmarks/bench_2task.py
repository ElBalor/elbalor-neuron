"""
2-task continual-learning benchmark: MNIST -> FashionMNIST.

Follows the paper's §8.4 protocol exactly:
    - ArchD_MLP 784 -> 256 -> 256, per-task heads Linear(512, 10)
    - SGD momentum 0.9, lr = 1e-2, batch 32, 5 epochs per task, seed 0
    - Per-task optimizer via get_task_parameters(t)      (§5.1)
    - Orthogonal gradient projection after backward      (§5.3)
    - Per-task thermal snapshots; each seen task is evaluated under
      ITS OWN end-of-training snapshot, then the current state is
      restored (§5.2 — the cross-task snapshot preservation is the
      load-bearing part; eval-mode guards are belt-and-suspenders).

Dense baseline uses the SAME per-task-optimizer plumbing (apples-to-apples:
tests whether the neuron does the work, not the plumbing).

Usage:
    python bench_2task.py                # both models, 5 epochs
    python bench_2task.py elbalor        # ArchD only
    python bench_2task.py dense          # dense baseline only
    python bench_2task.py both --device cuda
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from elbalor import (ArchD_MLP, project_gradients_orthogonal,
                     ElbalorGradientReserve, unitary_transport,
                     project_gradients_orthogonal_with_reserve,
                     inject_reserve_release)

DATA_DIR = os.environ.get(
    "NECRO_BENCH_DATA",
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "Edge-Of-Chaos", "data"),
)

# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def load_dataset(name, data_root):
    """Load MNIST / FashionMNIST from the cached IDX files."""
    paths = {
        "mnist": os.path.join(data_root, "MNIST", "raw"),
        "fashionmnist": os.path.join(data_root, "FashionMNIST", "raw"),
    }
    d = paths[name.lower()]
    import struct

    def read_idx(path):
        with open(path, "rb") as f:
            zero, dtype, ndim = struct.unpack(">HBB", f.read(4))
            assert zero == 0
            shape = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
            return np.frombuffer(f.read(), dtype=np.uint8).reshape(shape)

    x = read_idx(os.path.join(d, "train-images-idx3-ubyte"))
    y = read_idx(os.path.join(d, "train-labels-idx1-ubyte"))
    xt = read_idx(os.path.join(d, "t10k-images-idx3-ubyte"))
    yt = read_idx(os.path.join(d, "t10k-labels-idx1-ubyte"))
    x = torch.from_numpy(x.copy()).float().div_(255.0).view(-1, 784)
    y = torch.from_numpy(y.copy()).long()
    xt = torch.from_numpy(xt.copy()).float().div_(255.0).view(-1, 784)
    yt = torch.from_numpy(yt.copy()).long()
    return (x, y), (xt, yt)


def make_loader(x, y, batch_size, shuffle):
    ds = TensorDataset(x, y)
    g = torch.Generator()
    g.manual_seed(0)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g)


# ----------------------------------------------------------------------
# Dense baseline (same protocol + same per-task plumbing, SiLU MLP)
# ----------------------------------------------------------------------
class DenseMLP(nn.Module):
    def __init__(self, num_tasks=2, hidden=256):
        super().__init__()
        self.fc1 = nn.Linear(784, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.heads = nn.ModuleList(
            [nn.Linear(hidden, 10) for _ in range(num_tasks)]
        )

    def forward(self, x, task_idx):
        h = F.silu(self.fc1(x))
        h = F.silu(self.fc2(h))
        return self.heads[task_idx](h)

    def get_task_parameters(self, task_idx):
        return [
            self.fc1.weight, self.fc1.bias,
            self.fc2.weight, self.fc2.bias,
            *self.heads[task_idx].parameters(),
        ]


# ----------------------------------------------------------------------
# Eval — read-only forward (eval mode guards buffers; §5.2)
# ----------------------------------------------------------------------
@torch.no_grad()
def eval_task(model, loader, task_idx, device):
    was_training = model.training
    model.eval()
    correct, total = 0, 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        out = model(xb, task_idx)
        correct += (out.argmax(dim=1) == yb).sum().item()
        total += yb.numel()
    if was_training:
        model.train()
    return correct / max(total, 1)


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------
def train_task(model, train_loader, task_idx, epochs, is_archd, log_prefix, device,
               reserves=None, transport=None, pretrain_adamw=True):
    params = model.get_task_parameters(task_idx)
    # Your protocol: AdamW for the first data (pretraining), SGD + momentum for
    # everything after (continual). They are different regimes and must not
    # share an optimizer.
    if task_idx == 0 and pretrain_adamw:
        opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2)
        print(f"    {log_prefix} optimizer: AdamW lr=1e-3 wd=1e-2 (pretraining)",
              flush=True)
    else:
        opt = torch.optim.SGD(params, lr=1e-2, momentum=0.9)
        print(f"    {log_prefix} optimizer: SGD lr=1e-2 momentum=0.9 (continual)",
              flush=True)
    model.train()
    t0 = time.time()
    for ep in range(epochs):
        running = 0.0
        n_batches = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad()
            logits = model(xb, task_idx)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            if is_archd:
                # Nothing is protected during pretraining: there is no frozen
                # subspace yet, so nothing can be blocked and the reserve must
                # stay empty. Reserve activates only once there is something
                # to protect.
                if reserves is None or task_idx == 0:
                    project_gradients_orthogonal(model)
                else:
                    # capture the refused component, then send it back through
                    # the legal complement, into the optimizer
                    project_gradients_orthogonal_with_reserve(model, reserve=reserves)
                    inject_reserve_release(model, reserves, *transport)
            opt.step()
            if is_archd:
                model.apply_therma_updates()
            running += loss.item()
            n_batches += 1
        print(
            f"  {log_prefix} epoch {ep + 1}/{epochs} "
            f"loss={running / n_batches:.4f} ({time.time() - t0:.0f}s)",
            flush=True,
        )


def run(model_kind, epochs, data_root, device, use_reserve=False,
        pretrain_adamw=True):
    torch.manual_seed(0)
    np.random.seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(0)

    label = model_kind.upper() + ("+RESERVE" if use_reserve else "")
    print(f"=== {label} : 2-task MNIST -> FashionMNIST ===", flush=True)
    print(f"    device: {device}", flush=True)

    (x0, y0), (x0t, y0t) = load_dataset("mnist", data_root)
    (x1, y1), (x1t, y1t) = load_dataset("fashionmnist", data_root)

    loaders = {
        0: (make_loader(x0, y0, 32, True), make_loader(x0t, y0t, 512, False)),
        1: (make_loader(x1, y1, 32, True), make_loader(x1t, y1t, 512, False)),
    }

    is_archd = model_kind == "elbalor"
    if is_archd:
        model = ArchD_MLP(input_dim=784, hidden_dims=(256, 256),
                          output_dim=10, num_tasks=2)
    else:
        model = DenseMLP(num_tasks=2, hidden=256)
    model = model.to(device)

    reserves = None
    if is_archd and use_reserve:
        reserves = {n: ElbalorGradientReserve.from_parameter(p)
                    for n, p in model.named_parameters()
                    if p.is_complex() and p.dim() >= 2}
        n_rows = list(reserves.values())[0].reserve.shape[0]
        transport = unitary_transport(n_rows, seed=0,
                                      device=next(model.parameters()).device)
        print(f"    conservative complex reserve: ON {list(reserves)}", flush=True)
        print(f"    transport: unitary {n_rows}x{n_rows}, release_rate=0.1, decay=0.95",
              flush=True)
    else:
        transport = None

    snapshots = {}
    r = {}

    # ---- Task 0 ----
    print("[Task 0: MNIST] training...", flush=True)
    train_task(model, loaders[0][0], 0, epochs, is_archd, "T0", device,
               reserves=reserves, transport=transport,
               pretrain_adamw=pretrain_adamw)
    if is_archd:
        snapshots[0] = model.snapshot()

    # Evaluate Task 0 under its own end-of-training snapshot (== current).
    if is_archd:
        model.restore(snapshots[0])
    r[(0, 0)] = eval_task(model, loaders[0][1], 0, device)
    print(f"  Task0 acc after Task0: {r[(0, 0)]:.4f}", flush=True)

    # ---- Task 1 ----
    print("[Task 1: FashionMNIST] training...", flush=True)
    train_task(model, loaders[1][0], 1, epochs, is_archd, "T1", device,
               reserves=reserves, transport=transport,
               pretrain_adamw=pretrain_adamw)
    if is_archd:
        snapshots[1] = model.snapshot()

    # §5.2 protocol: each seen task is evaluated under ITS OWN snapshot,
    # then the current state is restored.
    if is_archd:
        model.restore(snapshots[0])
        r[(0, 1)] = eval_task(model, loaders[0][1], 0, device)
        model.restore(snapshots[1])
        r[(1, 1)] = eval_task(model, loaders[1][1], 1, device)
        model.restore(snapshots[1])  # current state == snapshots[1]
    else:
        r[(0, 1)] = eval_task(model, loaders[0][1], 0, device)
        r[(1, 1)] = eval_task(model, loaders[1][1], 1, device)

    print(f"  Task0 acc after Task1: {r[(0, 1)]:.4f}", flush=True)
    print(f"  Task1 acc after Task1: {r[(1, 1)]:.4f}", flush=True)

    # ---- Summary ----
    forgetting_t0 = r[(0, 0)] - r[(0, 1)]
    avg_final = (r[(0, 1)] + r[(1, 1)]) / 2
    print(flush=True)
    print(f"--- {label} summary ---", flush=True)
    print("Accuracy matrix R[i,j] = acc on task i after training task j:", flush=True)
    print(f"  R = [[{r[(0, 0)]:.4f}, {r[(0, 1)]:.4f}],", flush=True)
    print(f"       [   —   , {r[(1, 1)]:.4f}]]", flush=True)
    print(f"Forgetting (Task 0): {forgetting_t0:.4f}", flush=True)
    print(f"Final avg accuracy:  {avg_final:.4f}", flush=True)
    return r, forgetting_t0, avg_final


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="both",
                    choices=["elbalor", "dense", "both"])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--data-root", default=DATA_DIR)
    ap.add_argument("--sgd-both", action="store_true",
                    help="Reproduce the old protocol: SGD for every task, "
                         "instead of AdamW pretrain then SGD continual.")
    ap.add_argument("--reserve", action="store_true",
                    help="Use the Conservative Complex Gradient Reserve "
                         "(capture proj*W, release through transport).")
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cpu", "cuda"],
                    help="Compute device. 'auto' picks cuda if available.")
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if args.model in ("elbalor", "both"):
        run("elbalor", args.epochs, args.data_root, device,
            use_reserve=args.reserve, pretrain_adamw=not args.sgd_both)
        print(flush=True)
    if args.model in ("dense", "both"):
        run("dense", args.epochs, args.data_root, device)