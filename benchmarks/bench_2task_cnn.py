"""
2-task continual-learning benchmark: MNIST -> FashionMNIST (CNN variants).

Same §8.4 protocol as bench_2task.py, but the backbone is convolutional:
    Elbalor-CNN : ArchD_Conv2d(1->32->64) + per-task Linear heads
    Dense-CNN   : same topology, plain nn.Conv2d, SiLU, per-task heads

Per-task optimizer via get_task_parameters(t), orthogonal projection
after backward (Elbalor only), thermal snapshots per task (§5.2).

Usage:
    python bench_2task_cnn.py                # both models, 5 epochs
    python bench_2task_cnn.py elbalor
    python bench_2task_cnn.py dense
    python bench_2task_cnn.py both --device cuda --epochs 7
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from elbalor import ArchD_CNN, project_gradients_orthogonal

DATA_DIR = os.environ.get(
    "NECRO_BENCH_DATA",
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "Edge-Of-Chaos", "data"),
)


# ----------------------------------------------------------------------
# Data (same as bench_2task, but keep [N, 1, 28, 28])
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
    x = torch.from_numpy(x.copy()).float().div_(255.0).view(-1, 1, 28, 28)
    y = torch.from_numpy(y.copy()).long()
    xt = torch.from_numpy(xt.copy()).float().div_(255.0).view(-1, 1, 28, 28)
    yt = torch.from_numpy(yt.copy()).long()
    return (x, y), (xt, yt)


def make_loader(x, y, batch_size, shuffle):
    ds = TensorDataset(x, y)
    g = torch.Generator()
    g.manual_seed(0)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g)


# ----------------------------------------------------------------------
# Dense CNN baseline (same topology, plain convs, SiLU)
# ----------------------------------------------------------------------
class DenseCNN(nn.Module):
    def __init__(self, num_tasks=2, c1=32, c2=64):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.pool = nn.AvgPool2d(2, 2)
        self.feat_dim = c2 * 7 * 7
        self.heads = nn.ModuleList(
            [nn.Linear(self.feat_dim, 10) for _ in range(num_tasks)]
        )

    def forward(self, x, task_idx):
        h = self.pool(F.silu(self.conv1(x)))
        h = self.pool(F.silu(self.conv2(h)))
        h = h.flatten(1)
        return self.heads[task_idx](h)

    def get_task_parameters(self, task_idx):
        return [
            self.conv1.weight, self.conv1.bias,
            self.conv2.weight, self.conv2.bias,
            *self.heads[task_idx].parameters(),
        ]


# ----------------------------------------------------------------------
# Eval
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
def train_task(model, train_loader, task_idx, epochs, is_archd, log_prefix, device):
    opt = torch.optim.SGD(
        model.get_task_parameters(task_idx), lr=1e-2, momentum=0.9
    )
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
                project_gradients_orthogonal(model)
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


def run(model_kind, epochs, data_root, device):
    torch.manual_seed(0)
    np.random.seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(0)

    print(f"=== {model_kind.upper()}-CNN : 2-task MNIST -> FashionMNIST ===", flush=True)
    print(f"    device: {device}", flush=True)

    (x0, y0), (x0t, y0t) = load_dataset("mnist", data_root)
    (x1, y1), (x1t, y1t) = load_dataset("fashionmnist", data_root)

    loaders = {
        0: (make_loader(x0, y0, 32, True), make_loader(x0t, y0t, 512, False)),
        1: (make_loader(x1, y1, 32, True), make_loader(x1t, y1t, 512, False)),
    }

    is_archd = model_kind == "elbalor"
    if is_archd:
        model = ArchD_CNN(in_channels=1, hidden_channels=(32, 64),
                          output_dim=10, num_tasks=2)
    else:
        model = DenseCNN(num_tasks=2, c1=32, c2=64)
    model = model.to(device)

    snapshots = {}
    r = {}

    # ---- Task 0 ----
    print("[Task 0: MNIST] training...", flush=True)
    train_task(model, loaders[0][0], 0, epochs, is_archd, "T0", device)
    if is_archd:
        snapshots[0] = model.snapshot()

    if is_archd:
        model.restore(snapshots[0])
    r[(0, 0)] = eval_task(model, loaders[0][1], 0, device)
    print(f"  Task0 acc after Task0: {r[(0, 0)]:.4f}", flush=True)

    # ---- Task 1 ----
    print("[Task 1: FashionMNIST] training...", flush=True)
    train_task(model, loaders[1][0], 1, epochs, is_archd, "T1", device)
    if is_archd:
        snapshots[1] = model.snapshot()

    if is_archd:
        model.restore(snapshots[0])
        r[(0, 1)] = eval_task(model, loaders[0][1], 0, device)
        model.restore(snapshots[1])
        r[(1, 1)] = eval_task(model, loaders[1][1], 1, device)
    else:
        r[(0, 1)] = eval_task(model, loaders[0][1], 0, device)
        r[(1, 1)] = eval_task(model, loaders[1][1], 1, device)

    print(f"  Task0 acc after Task1: {r[(0, 1)]:.4f}", flush=True)
    print(f"  Task1 acc after Task1: {r[(1, 1)]:.4f}", flush=True)

    # ---- Summary ----
    forgetting_t0 = r[(0, 0)] - r[(0, 1)]
    avg_final = (r[(0, 1)] + r[(1, 1)]) / 2
    print(flush=True)
    print(f"--- {model_kind.upper()}-CNN summary ---", flush=True)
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
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cpu", "cuda"],
                    help="Compute device. 'auto' picks cuda if available.")
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if args.model in ("elbalor", "both"):
        run("elbalor", args.epochs, args.data_root, device)
        print(flush=True)
    if args.model in ("dense", "both"):
        run("dense", args.epochs, args.data_root, device)
