"""
Three-arm continual learning benchmark with the full causal Elbàlor Neuron
(Architecture D + Complex-STDP + Pearl-style interventional memory).

Arm A: SGD on both tasks, p_min=0.0, project_ortho       (paper protocol)
Arm B: AdamW task 0 (p_min=1.0), SGD task 1 (p_min=0.0)  (optimizer switch)
Arm C: AdamW on both tasks, p_min=0.0                    (AdamW control)

Causality runs inside every forward pass of the neuron:
    1. Observational path -> writes C_obs using activation `a`.
    2. Interventional path -> forces a random subset of input features,
       writes C_do using the intervened activation `a_do`.

After each arm, the script prints C_obs.norm(), C_do.norm(), C_struct.norm()
to verify the causal memory populated. commit_domain() is called at the end
of each task to update C_struct from the cross-domain variance of C_do.

Usage:
    python bench_3arms_causal.py --epochs 7 --device cuda
"""

import argparse, math, os, struct, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ═══════════════════════════════════════════════════════════════
# Complex metabolic activation (Wirtinger backward)
# ═══════════════════════════════════════════════════════════════
class NecroComplexActivation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, phase_shift):
        r = z.abs().clamp(min=1e-6)
        theta = torch.atan2(z.imag, z.real)
        phi_r = 0.5 * (1.0 + torch.erf(r / math.sqrt(2.0)))
        m = r * phi_r
        to = theta + phase_shift
        ctx.save_for_backward(z, r, theta, phi_r, phase_shift, m)
        return torch.complex(m * torch.cos(to), m * torch.sin(to))

    @staticmethod
    def backward(ctx, grad_output):
        z, r, theta, phi_r, phase_shift, m = ctx.saved_tensors
        go = grad_output
        dm_dr = phi_r + r * (1.0 / math.sqrt(2.0 * math.pi)) * torch.exp(-r**2 / 2.0)
        da_dm = torch.exp(1j * (theta + phase_shift))
        da_dtheta = 1j * m * torch.exp(1j * (theta + phase_shift))
        dr_dz = 0.5 * (z.conj() / r)
        dr_dz_conj = 0.5 * (z / r)
        z_safe = torch.where(z.abs() < 1e-6,
                             torch.complex(torch.full_like(z.real, 1e-6),
                                           torch.zeros_like(z.imag)), z)
        dtheta_dz = 1.0 / (2.0j * z_safe)
        dtheta_dz_conj = -1.0 / (2.0j * z_safe.conj())
        dy_dz = da_dm * dm_dr * dr_dz + da_dtheta * dtheta_dz
        dy_dzbar = da_dm * dm_dr * dr_dz_conj + da_dtheta * dtheta_dz_conj
        return go * torch.conj(dy_dz) + torch.conj(go) * dy_dzbar, None


# ═══════════════════════════════════════════════════════════════
# Architecture D — full causal neuron
# ═══════════════════════════════════════════════════════════════
class ArchD_STDP_Linear(nn.Module):
    def __init__(self, in_features, out_features, num_tasks,
                 stiffness=10.0, decay=0.999, tau_freeze=0.3,
                 phi_phase=0.999, p_min=0.0,
                 lr_attack=0.1, attack_threshold=1e-3, defensive_boost=0.01,
                 psi_C=0.005, phi_C=0.99, C_cap=0.5,
                 T_low=0.2, T_high=0.7, tau=0.05,
                 psi_do=0.01, domain_var_eps=1e-3,
                 intervention_fraction=0.1, intervention_value=0.0,
                 do_self_intervention=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, dtype=torch.cfloat)
        )
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.cfloat))
        nn.init.xavier_uniform_(self.weight.real, gain=1.0)
        nn.init.zeros_(self.weight.imag)

        # Metabolic state
        self.register_buffer("thermal_mag", torch.zeros(out_features))
        self.register_buffer("thermal_phase", torch.zeros(out_features))
        self.register_buffer("phase_mem", torch.zeros(out_features))
        self.register_buffer("fast_act", torch.zeros(out_features))
        self.register_buffer("slow_act", torch.zeros(out_features))
        self.register_buffer("delta_smooth", torch.zeros(out_features))

        self.small_dim = max(1, min(32, out_features // 4))

        # C_obs
        self.register_buffer("C_real", torch.zeros(self.small_dim, self.small_dim))
        self.register_buffer("C_imag", torch.zeros(self.small_dim, self.small_dim))

        # C_do
        self.register_buffer("C_do_real", torch.zeros(self.small_dim, self.small_dim))
        self.register_buffer("C_do_imag", torch.zeros(self.small_dim, self.small_dim))

        # C_struct
        self.register_buffer("C_struct_real", torch.zeros(self.small_dim, self.small_dim))
        self.register_buffer("C_struct_imag", torch.zeros(self.small_dim, self.small_dim))

        # Welford accumulators
        self.register_buffer("C_domain_mean_real", torch.zeros(self.small_dim, self.small_dim))
        self.register_buffer("C_domain_mean_imag", torch.zeros(self.small_dim, self.small_dim))
        self.register_buffer("C_domain_M2_real", torch.zeros(self.small_dim, self.small_dim))
        self.register_buffer("C_domain_M2_imag", torch.zeros(self.small_dim, self.small_dim))
        self.register_buffer("C_domain_count", torch.tensor(0.0))

        self.C_proj_in = nn.Linear(out_features, self.small_dim, bias=False)
        self.C_proj_out = nn.Linear(self.small_dim, out_features, bias=False)
        nn.init.xavier_uniform_(self.C_proj_in.weight, gain=0.1)
        nn.init.zeros_(self.C_proj_out.weight)

        # Complex traces
        self.register_buffer("z_fast_real", torch.zeros(out_features))
        self.register_buffer("z_fast_imag", torch.zeros(out_features))
        self.register_buffer("z_slow_real", torch.zeros(out_features))
        self.register_buffer("z_slow_imag", torch.zeros(out_features))
        self.register_buffer("time_counter", torch.tensor(0.0))

        self.task_biases = nn.ParameterList([
            nn.Parameter(torch.zeros(out_features, dtype=torch.cfloat))
            for _ in range(num_tasks)
        ])
        for t in range(num_tasks):
            nn.init.xavier_uniform_(
                self.task_biases[t].real.unsqueeze(0), gain=0.1
            )

        self.stiffness = stiffness
        self.decay = decay
        self.tau_freeze = tau_freeze
        self.phi_phase = phi_phase
        self.p_min = p_min
        self.lr_attack = lr_attack
        self.attack_threshold = attack_threshold
        self.defensive_boost = defensive_boost
        self.psi_C = psi_C
        self.phi_C = phi_C
        self.C_cap = C_cap
        self.T_low, self.T_high, self.tau = T_low, T_high, tau

        self.psi_do = psi_do
        self.domain_var_eps = domain_var_eps
        self.intervention_fraction = intervention_fraction
        self.intervention_value = intervention_value
        self.do_self_intervention = do_self_intervention
        self.lambda_do = 1.0
        self.lambda_struct = 1.0
        self.use_structural_readout = False

        self._pending_phase_mem = None
        self._pending_mag = None

    def snapshot(self):
        return {n: b.clone() for n, b in self._buffers.items()}

    def restore(self, snap):
        with torch.no_grad():
            for n, v in snap.items():
                self._buffers[n].copy_(v)

    def _intervene_input(self, x):
        B, F = x.shape
        n = max(1, int(F * self.intervention_fraction))
        x_do = x.clone()
        scores = torch.rand(B, F, device=x.device)
        topn_idx = torch.topk(scores, n, dim=1).indices
        x_do.scatter_(1, topn_idx, self.intervention_value)
        return x_do

    def _compute_delta_C(self, activation, warmth, delta_z, proj_weight):
        act = activation.detach().abs().mean(dim=0)
        salience = warmth * act * delta_z.abs()
        gated = delta_z * salience
        W = proj_weight
        dzr = torch.matmul(W, gated.real) - torch.matmul(W, gated.imag)
        dzi = torch.matmul(W, gated.real) + torch.matmul(W, gated.imag)
        dz = torch.complex(dzr, dzi)
        return torch.outer(dz, dz.conj())

    def forward(self, x, task_idx=0):
        # ── 1. Observational forward ──
        z = x @ self.weight.t() + self.bias + self.task_biases[task_idx]

        p_raw = 1.0 - torch.tanh(self.thermal_mag / self.tau_freeze)
        p = torch.clamp(p_raw, min=self.p_min, max=1.0)

        frozen_mask = (1.0 - p).unsqueeze(0)
        phase_total = self.thermal_phase + frozen_mask * self.phase_mem

        a = NecroComplexActivation.apply(z, phase_total)

        if self.training:
            with torch.no_grad():
                self.time_counter += 1.0
                t = self.time_counter.item()
                ph = 2.0 * math.pi * t / 1_000_000.0

                act_obs = a.detach().abs().mean(dim=0)
                current = torch.complex(act_obs * math.cos(ph),
                                        act_obs * math.sin(ph))

                z_fast = torch.complex(self.z_fast_real, self.z_fast_imag)
                z_slow = torch.complex(self.z_slow_real, self.z_slow_imag)
                z_fast = 0.9 * z_fast + 0.1 * current
                z_slow = 0.95 * z_slow + 0.05 * current
                delta_z = z_fast - z_slow

                self.z_fast_real.copy_(z_fast.real)
                self.z_fast_imag.copy_(z_fast.imag)
                self.z_slow_real.copy_(z_slow.real)
                self.z_slow_imag.copy_(z_slow.imag)

                fast_new = 0.9 * self.fast_act + 0.1 * act_obs
                slow_new = 0.95 * self.slow_act + 0.05 * act_obs
                delta_act = fast_new - slow_new
                delta_smooth = 0.99 * self.delta_smooth + 0.01 * delta_act

                self.fast_act.copy_(fast_new)
                self.slow_act.copy_(slow_new)
                self.delta_smooth.copy_(delta_smooth)

                new_mag = self.decay * self.thermal_mag \
                          + (1.0 - self.decay) * torch.tanh(act_obs)
                self.thermal_mag.copy_(new_mag)

                phase_plasticity = torch.exp(-self.stiffness * self.thermal_mag)
                input_phase = torch.atan2(z.imag, z.real).mean(dim=0)
                phase_diff = input_phase - self.thermal_phase
                phase_diff = torch.atan2(
                    torch.sin(phase_diff), torch.cos(phase_diff)
                )
                new_phase = self.thermal_phase \
                            + (1.0 - self.decay) * phase_diff * phase_plasticity
                self.thermal_phase.copy_(new_phase)

                warmth = (
                    torch.sigmoid((self.thermal_mag - self.T_low) / self.tau)
                    * torch.sigmoid((self.T_high - self.thermal_mag) / self.tau)
                )

                # Observational write — uses activation `a`
                delta_C_obs = self._compute_delta_C(
                    a, warmth, delta_z, self.C_proj_in.weight
                )
                self._update_C_obs(delta_C_obs)

                # ── 2. Interventional forward (internal) ──
                if self.do_self_intervention:
                    x_do = self._intervene_input(x)
                    z_do = x_do @ self.weight.t() + self.bias \
                           + self.task_biases[task_idx]
                    a_do = NecroComplexActivation.apply(z_do, phase_total)

                    delta_C_do = self._compute_delta_C(
                        a_do, warmth, delta_z, self.C_proj_in.weight
                    )
                    self._update_C_do(delta_C_do)

        # ── 3. Readout ──
        a_small = self.C_proj_in(a.real) + 0j

        C_obs = torch.complex(self.C_real, self.C_imag)
        C_do = torch.complex(self.C_do_real, self.C_do_imag)
        C_st = torch.complex(self.C_struct_real, self.C_struct_imag)

        if self.use_structural_readout:
            C_combined = C_obs + self.lambda_do * C_do + self.lambda_struct * C_st
        else:
            C_combined = C_obs + self.lambda_do * C_do

        a_mem = torch.matmul(a_small, C_combined)
        a = a + self.C_proj_out(a_mem.real)

        # ── 4. Backward hook ──
        if self.training:
            def hook(grad):
                accepted = grad * p.unsqueeze(0)
                blocked = grad * (1.0 - p.unsqueeze(0))
                blocked_mag = blocked.norm(dim=0).clamp(min=1e-6)

                phase_update = self.lr_attack * torch.tanh(blocked_mag)
                self._pending_phase_mem = torch.remainder(
                    self.phi_phase * self.phase_mem + phase_update + math.pi,
                    2.0 * math.pi,
                ) - math.pi

                defensive_strength = (
                    torch.sigmoid((self.thermal_mag - 0.5) * 10.0)
                    * torch.sigmoid(
                        (blocked_mag - self.attack_threshold) * 1000.0
                    )
                )
                self._pending_mag = torch.clamp(
                    self.thermal_mag + self.defensive_boost * defensive_strength,
                    max=1.0,
                )
                return accepted

            z.register_hook(hook)

        return a

    def _update_C_obs(self, delta_C):
        C_mat = torch.complex(self.C_real, self.C_imag)
        col_norms = (C_mat.real ** 2 + C_mat.imag ** 2).sum(dim=0).sqrt()
        free_mask = (col_norms <= 0.1).float()
        mask_2d = torch.outer(free_mask, free_mask)

        C_flat = C_mat.flatten()
        dC_flat = delta_C.flatten()
        overlap = torch.vdot(C_flat, dC_flat) / (
            torch.vdot(C_flat, C_flat).real + 1e-8
        )
        delta_C_ortho = delta_C - overlap * C_mat * mask_2d

        new_C = C_mat + mask_2d * (
            self.psi_C * delta_C_ortho - (1.0 - self.phi_C) * C_mat
        )
        n = new_C.norm()
        if n > self.C_cap:
            new_C = new_C * (self.C_cap / (n + 1e-8))

        self.C_real.copy_(new_C.real)
        self.C_imag.copy_(new_C.imag)

    def _update_C_do(self, delta_C):
        C_mat = torch.complex(self.C_do_real, self.C_do_imag)
        col_norms = (C_mat.real ** 2 + C_mat.imag ** 2).sum(dim=0).sqrt()
        free_mask = (col_norms <= 0.1).float()
        mask_2d = torch.outer(free_mask, free_mask)

        C_flat = C_mat.flatten()
        dC_flat = delta_C.flatten()
        overlap = torch.vdot(C_flat, dC_flat) / (
            torch.vdot(C_flat, C_flat).real + 1e-8
        )
        delta_C_ortho = delta_C - overlap * C_mat * mask_2d

        new_C = C_mat + mask_2d * (
            self.psi_do * delta_C_ortho - (1.0 - self.phi_C) * C_mat
        )
        n = new_C.norm()
        if n > self.C_cap:
            new_C = new_C * (self.C_cap / (n + 1e-8))

        self.C_do_real.copy_(new_C.real)
        self.C_do_imag.copy_(new_C.imag)

    def do_query(self, activation_real, intervention_idx,
                 intervention_value=0.0):
        a_do = activation_real.clone()
        a_do[..., intervention_idx] = intervention_value

        C_causal = torch.complex(self.C_do_real, self.C_do_imag)
        if self.use_structural_readout:
            C_causal = C_causal + torch.complex(
                self.C_struct_real, self.C_struct_imag
            )

        a_small = self.C_proj_in(a_do) + 0j
        effect = torch.matmul(a_small, C_causal)
        return self.C_proj_out(effect.real)

    def commit_domain(self):
        with torch.no_grad():
            self.C_domain_count += 1.0
            n = self.C_domain_count.item()

            delta_r = self.C_do_real - self.C_domain_mean_real
            self.C_domain_mean_real += delta_r / n
            self.C_domain_M2_real += delta_r * (
                self.C_do_real - self.C_domain_mean_real
            )

            delta_i = self.C_do_imag - self.C_domain_mean_imag
            self.C_domain_mean_imag += delta_i / n
            self.C_domain_M2_imag += delta_i * (
                self.C_do_imag - self.C_domain_mean_imag
            )

            if n >= 2:
                var_r = self.C_domain_M2_real / (n - 1)
                var_i = self.C_domain_M2_imag / (n - 1)

                w_r = 1.0 / (var_r + self.domain_var_eps)
                w_i = 1.0 / (var_i + self.domain_var_eps)

                w_r = w_r / (w_r.max() + 1e-8)
                w_i = w_i / (w_i.max() + 1e-8)

                self.C_struct_real.copy_(self.C_do_real * w_r)
                self.C_struct_imag.copy_(self.C_do_imag * w_i)

    def enable_structural_readout(self, enable=True):
        self.use_structural_readout = enable

    def apply_updates(self):
        with torch.no_grad():
            if self._pending_phase_mem is not None:
                self.phase_mem.copy_(self._pending_phase_mem)
                self._pending_phase_mem = None
            if self._pending_mag is not None:
                self.thermal_mag.copy_(self._pending_mag)
                self._pending_mag = None


# ═══════════════════════════════════════════════════════════════
# MLP wrapper
# ═══════════════════════════════════════════════════════════════
class ArchD_MLP(nn.Module):
    def __init__(self, input_dim=784, hidden_dims=(256, 256),
                 output_dim=10, num_tasks=2, p_min=0.0):
        super().__init__()
        self.fc1 = ArchD_STDP_Linear(input_dim, hidden_dims[0], num_tasks, p_min=p_min)
        self.fc2 = ArchD_STDP_Linear(hidden_dims[0], hidden_dims[1], num_tasks, p_min=p_min)
        self.heads = nn.ModuleList([
            nn.Linear(hidden_dims[1] * 2, output_dim) for _ in range(num_tasks)])

    def forward(self, x, task_idx):
        x = torch.complex(x, torch.zeros_like(x))
        h = self.fc1(x, task_idx)
        h = self.fc2(h, task_idx)
        h = torch.cat([h.real, h.imag], dim=-1)
        return self.heads[task_idx](h)

    def get_task_parameters(self, task_idx):
        return [
            self.fc1.weight, self.fc1.bias, self.fc1.task_biases[task_idx],
            self.fc2.weight, self.fc2.bias, self.fc2.task_biases[task_idx],
            *self.heads[task_idx].parameters()]

    def apply_therma_updates(self):
        self.fc1.apply_updates()
        self.fc2.apply_updates()

    def commit_domain(self):
        self.fc1.commit_domain()
        self.fc2.commit_domain()

    def enable_structural_readout(self, enable=True):
        self.fc1.enable_structural_readout(enable)
        self.fc2.enable_structural_readout(enable)

    def set_p_min(self, value):
        self.fc1.p_min = value
        self.fc2.p_min = value

    def snapshot(self):
        return {"fc1": self.fc1.snapshot(), "fc2": self.fc2.snapshot()}

    def restore(self, s):
        self.fc1.restore(s["fc1"])
        self.fc2.restore(s["fc2"])

    def causal_stats(self):
        return {
            "C_obs": self.fc1.C_real.norm().item() + self.fc2.C_real.norm().item(),
            "C_do": self.fc1.C_do_real.norm().item() + self.fc2.C_do_real.norm().item(),
            "C_struct": self.fc1.C_struct_real.norm().item() + self.fc2.C_struct_real.norm().item(),
        }


def project_ortho(model, eps=1e-6):
    for _, p in model.named_parameters():
        if p.grad is not None and p.is_complex() and p.dim() >= 2:
            W, G = p.data, p.grad.data
            n = torch.sum(W.abs()**2, dim=1, keepdim=True) + eps
            proj = torch.sum((W.conj() * G).real, dim=1, keepdim=True) / n
            p.grad.data = G - proj * W


# ═══════════════════════════════════════════════════════════════
# Data
# ═══════════════════════════════════════════════════════════════
DATA_DIR = os.environ.get(
    "NECRO_BENCH_DATA",
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "Edge-Of-Chaos", "data"))


def load_dataset(name, root):
    paths = {"mnist": os.path.join(root, "MNIST", "raw"),
             "fashionmnist": os.path.join(root, "FashionMNIST", "raw")}
    d = paths[name.lower()]

    def read_idx(p):
        with open(p, "rb") as f:
            _, _, ndim = struct.unpack(">HBB", f.read(4))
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


def loader(x, y, bs, shuffle):
    g = torch.Generator()
    g.manual_seed(0)
    return DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=bs,
                      shuffle=shuffle, generator=g)


# ═══════════════════════════════════════════════════════════════
# Train / eval
# ═══════════════════════════════════════════════════════════════
def train_task(model, task_idx, tr_loader, epochs, dev, optimizer_kind,
               use_proj, lr, log_prefix):
    if optimizer_kind == "sgd":
        opt = torch.optim.SGD(model.get_task_parameters(task_idx),
                              lr=lr, momentum=0.9)
    elif optimizer_kind == "adamw":
        opt = torch.optim.AdamW(model.get_task_parameters(task_idx),
                                lr=lr, weight_decay=0.01)
    else:
        raise ValueError(optimizer_kind)

    model.train()
    t0 = time.time()
    for ep in range(epochs):
        run, n = 0.0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            logits = model(xb, task_idx)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            if use_proj:
                project_ortho(model)
            torch.nn.utils.clip_grad_norm_(model.get_task_parameters(task_idx), 1.0)
            opt.step()
            model.apply_therma_updates()
            run += loss.item()
            n += 1
        print(f"  {log_prefix} epoch {ep+1}/{epochs} loss={run/n:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)


@torch.no_grad()
def eval_task(model, loader_, task_idx, dev, snap=None):
    model.eval()
    if snap is not None:
        cur = model.snapshot()
        model.restore(snap)
    correct, total = 0, 0
    for xb, yb in loader_:
        xb, yb = xb.to(dev), yb.to(dev)
        out = model(xb, task_idx)
        correct += (out.argmax(1) == yb).sum().item()
        total += yb.numel()
    if snap is not None:
        model.restore(cur)
    model.train()
    return correct / max(total, 1)


# ═══════════════════════════════════════════════════════════════
# Run one arm
# ═══════════════════════════════════════════════════════════════
def run_arm(name, arm, epochs, lr_sgd, lr_adamw, bs, dev, task_loaders):
    print("\n" + "="*60)
    print(f"ARM: {name}")
    print("="*60)
    torch.manual_seed(0)
    np.random.seed(0)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(0)

    model = ArchD_MLP(input_dim=784, hidden_dims=(256, 256),
                      output_dim=10, num_tasks=2).to(dev)
    (tr0, te0), (tr1, te1) = task_loaders

    # Task 0 setup
    if arm["t0_opt"] == "adamw":
        model.set_p_min(1.0)
        lr0 = lr_adamw
    else:
        model.set_p_min(0.0)
        lr0 = lr_sgd

    print("[Task 0: MNIST]")
    train_task(model, 0, loader(*tr0, bs, True), epochs, dev,
               arm["t0_opt"], arm["t0_proj"], lr0, "T0")
    model.commit_domain()
    snap0 = model.snapshot()
    acc00 = eval_task(model, loader(*te0, 512, False), 0, dev, snap0)
    print(f"  T0 after T0: {acc00:.4f}")
    print(f"  Causal norms after T0: {model.causal_stats()}")

    # Task 1 setup
    if arm["t1_pmin"] == 1.0:
        model.set_p_min(1.0)
    else:
        model.set_p_min(0.0)
    lr1 = lr_adamw if arm["t1_opt"] == "adamw" else lr_sgd

    print("[Task 1: FashionMNIST]")
    train_task(model, 1, loader(*tr1, bs, True), epochs, dev,
               arm["t1_opt"], arm["t1_proj"], lr1, "T1")
    model.commit_domain()
    snap1 = model.snapshot()

    acc01 = eval_task(model, loader(*te0, 512, False), 0, dev, snap0)
    acc11 = eval_task(model, loader(*te1, 512, False), 1, dev, snap1)
    print(f"  T0 after T1: {acc01:.4f}")
    print(f"  T1 after T1: {acc11:.4f}")
    print(f"  Causal norms after T1: {model.causal_stats()}")

    forget = acc00 - acc01
    avg = (acc01 + acc11) / 2
    print(f"\n--- {name} ---")
    print(f"  R = [[{acc00:.4f}, {acc01:.4f}], [  —  , {acc11:.4f}]]")
    print(f"  Forgetting: {forget:.4f}")
    print(f"  Avg:        {avg:.4f}")
    return forget, avg, (acc00, acc01, acc11)


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=7)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr-sgd", type=float, default=1e-2)
    ap.add_argument("--lr-adamw", type=float, default=3e-4)
    ap.add_argument("--data-root", default=DATA_DIR)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available())
                       else a.device if a.device != "auto" else "cpu")
    print(f"device: {dev}")

    tr0, te0 = load_dataset("mnist", a.data_root)
    tr1, te1 = load_dataset("fashionmnist", a.data_root)
    task_loaders = ((tr0, te0), (tr1, te1))

    ARM_A = dict(t0_opt="sgd",   t0_proj=True,  t1_opt="sgd",   t1_proj=True,  t1_pmin=0.0)
    ARM_B = dict(t0_opt="adamw", t0_proj=False, t1_opt="sgd",   t1_proj=True,  t1_pmin=0.0)
    ARM_C = dict(t0_opt="adamw", t0_proj=False, t1_opt="adamw", t1_proj=False, t1_pmin=0.0)

    print("\n########## ARM A: SGD | SGD ##########")
    fa, aa, _ = run_arm("A: SGD | SGD", ARM_A, a.epochs, a.lr_sgd, a.lr_adamw,
                        a.batch_size, dev, task_loaders)

    print("\n########## ARM B: AdamW | SGD ##########")
    fb, ab, _ = run_arm("B: AdamW | SGD", ARM_B, a.epochs, a.lr_sgd, a.lr_adamw,
                        a.batch_size, dev, task_loaders)

    print("\n########## ARM C: AdamW | AdamW ##########")
    fc, ac, _ = run_arm("C: AdamW | AdamW", ARM_C, a.epochs, a.lr_sgd, a.lr_adamw,
                        a.batch_size, dev, task_loaders)

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"  A  SGD | SGD        forgetting={fa:.4f}  avg={aa:.4f}")
    print(f"  B  AdamW | SGD      forgetting={fb:.4f}  avg={ab:.4f}")
    print(f"  C  AdamW | AdamW    forgetting={fc:.4f}  avg={ac:.4f}")