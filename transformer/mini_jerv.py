"""
Mini-Jerv — nanoGPT with full Elbàlor neuron (Larmor phase driver,
thermal cap, widened warmth band) + Mirror KV attention.

Base pretraining: single task, AdamW, p_min=1.0.
Everything on: C_obs, C_do, C_stat, phase_mem, traces, Mirror KV, autonomy.

Usage:
    python mini_jerv.py --data-path path.jsonl --steps 2000 --device cuda
"""

import argparse, json, math, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F

from elbalor import (
    ArchD_STDP_Linear,
    NecroComplexActivation,
    project_gradients_orthogonal,
)


# ═════════════════════════════════════════════════════════════
# Larmor ArchD — subclass with per-token phase, thermal cap, wide warmth
# ═════════════════════════════════════════════════════════════
class LarmorArchD(ArchD_STDP_Linear):
    """
    ArchD with three fixes for transformer-scale training:

      1. Per-token Larmor phase driver — each feature has its own
         frequency omega[i]; each token position gets its own phase.
         delta_z now carries real phase content.

      2. Thermal cap at 0.9 — never saturates to 1.0, keeps the
         warmth gate alive across the plastic band.

      3. Widened warmth band (T_high=1.3, tau=0.1) — the plastic zone
         spans a real range, not a razor-thin window.
    """

    def __init__(self, in_features, out_features, num_tasks=None, **kwargs):
        kwargs.setdefault("T_low", 0.2)
        kwargs.setdefault("T_high", 1.3)
        kwargs.setdefault("tau", 0.1)
        super().__init__(in_features, out_features, num_tasks, **kwargs)

        # Per-feature Larmor frequencies
        omega = torch.linspace(0.01, 0.1, out_features)
        self.register_buffer("omega", omega)

        # Exponential weights for within-sequence trace aggregation
        self.register_buffer("decay_f", torch.tensor(0.9))
        self.register_buffer("decay_s", torch.tensor(0.95))

    def forward(self, x, task_idx=0, seq_len=None):
        # x: (B*T, F) complex when seq_len given, else (B, F)
        z = x @ self.weight.t() + self.bias
        if self.task_bias_mode == "fixed":
            z = z + self.task_biases[task_idx]
        elif self.task_bias_mode == "emergent":
            z = z + self.task_bias

        p_raw = 1.0 - torch.tanh(self.thermal_mag / self.tau_freeze)
        p = torch.clamp(p_raw, min=self.p_min, max=1.0)
        frozen_mask = (1.0 - p).unsqueeze(0)
        phase_total = self.thermal_phase + frozen_mask * self.phase_mem

        a = NecroComplexActivation.apply(z, phase_total)

        learning_now = self.training or self.inference_learning

        if learning_now:
            with torch.no_grad():
                if self.training:
                    self._psi_scale = 1.0
                else:
                    self._psi_scale = self._autonomy_gate()

                B_T = a.shape[0]
                F_dim = self.out_features
                T = seq_len if seq_len is not None else 1
                B = B_T // T

                self.time_counter += float(T)

                # ── Build `current` (F,) complex with per-token phase ──
                act = a.detach().abs()  # (B*T, F) real
                if seq_len is not None and T > 1:
                    pos = torch.arange(T, device=x.device).repeat(B)  # (B*T,)
                    phases = pos.unsqueeze(-1).float() * self.omega.unsqueeze(0)
                    current_flat = act * torch.exp(1j * phases)  # (B*T, F)

                    # (B, T, F) reshape and weighted sum over T
                    current_seq = current_flat.view(B, T, F_dim)
                    weights = self.decay_f ** torch.arange(
                        T - 1, -1, -1, device=x.device
                    ).float()
                    weights = weights / weights.sum()
                    current_per_seq = (
                        current_seq * weights.view(1, T, 1)
                    ).sum(dim=1)  # (B, F) complex
                    current = current_per_seq.mean(dim=0)  # (F,)
                else:
                    act_mean = act.mean(dim=0)
                    t = self.time_counter.item()
                    ph = 2.0 * math.pi * t / 1_000_000.0
                    current = torch.complex(
                        act_mean * math.cos(ph),
                        act_mean * math.sin(ph),
                    )

                # ── Complex traces ──
                z_fast = torch.complex(self.z_fast_real, self.z_fast_imag)
                z_slow = torch.complex(self.z_slow_real, self.z_slow_imag)
                z_fast = 0.9 * z_fast + 0.1 * current
                z_slow = 0.95 * z_slow + 0.05 * current
                delta_z = z_fast - z_slow

                self.z_fast_real.copy_(z_fast.real)
                self.z_fast_imag.copy_(z_fast.imag)
                self.z_slow_real.copy_(z_slow.real)
                self.z_slow_imag.copy_(z_slow.imag)

                # ── Real activity traces ──
                act_obs = act.mean(dim=0)
                fast_new = 0.9 * self.fast_act + 0.1 * act_obs
                slow_new = 0.95 * self.slow_act + 0.05 * act_obs
                delta_act = fast_new - slow_new
                delta_smooth = 0.99 * self.delta_smooth + 0.01 * delta_act

                self.fast_act.copy_(fast_new)
                self.slow_act.copy_(slow_new)
                self.delta_smooth.copy_(delta_smooth)

                # ── Thermal update WITH CAP ──
                new_mag = self.decay * self.thermal_mag \
                          + (1.0 - self.decay) * torch.tanh(act_obs)
                new_mag = new_mag.clamp(max=0.9)
                self.thermal_mag.copy_(new_mag)

                # ── Phase plasticity ──
                phase_plasticity = torch.exp(-self.stiffness * self.thermal_mag)
                input_phase = torch.atan2(z.imag, z.real).mean(dim=0)
                phase_diff = input_phase - self.thermal_phase
                phase_diff = torch.atan2(
                    torch.sin(phase_diff), torch.cos(phase_diff)
                )
                new_phase = self.thermal_phase \
                            + (1.0 - self.decay) * phase_diff * phase_plasticity
                self.thermal_phase.copy_(new_phase)

                # ── Warmth gate (wider band) ──
                warmth = (
                    torch.sigmoid((self.thermal_mag - self.T_low) / self.tau)
                    * torch.sigmoid((self.T_high - self.thermal_mag) / self.tau)
                )

                # ── Observational write ──
                delta_C_obs = self._compute_delta_C(
                    a, warmth, delta_z, self.C_proj_in.weight
                )
                self._update_C_obs(delta_C_obs, self._psi_scale)

                # ── Interventional write ──
                if self.do_self_intervention:
                    x_do_real = self._intervene_input(x.real)
                    x_do = torch.complex(x_do_real,
                                         torch.zeros_like(x_do_real))
                    z_do = x_do @ self.weight.t() + self.bias
                    if self.task_bias_mode == "fixed":
                        z_do = z_do + self.task_biases[task_idx]
                    elif self.task_bias_mode == "emergent":
                        z_do = z_do + self.task_bias

                    a_do = NecroComplexActivation.apply(z_do, phase_total)
                    delta_C_do = self._compute_delta_C(
                        a_do, warmth, delta_z, self.C_proj_in.weight
                    )
                    self._update_C_do(delta_C_do, self._psi_scale)

        # ── Readout ──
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

        # ── Backward hook ──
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


# ═════════════════════════════════════════════════════════════
# Mirror KV Attention
# ═════════════════════════════════════════════════════════════
class MirrorKVAttention(nn.Module):
    """
    Causal self-attention where K and V are rotated by a per-position
    phase (Larmor-style, per-dimension). Cache is a phase constellation.
    Recall by conjugate rotation is exact.
    """

    def __init__(self, n_embd, n_head, block_size, dropout=0.1):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.block_size = block_size

        self.q_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.k_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.v_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.o_proj = nn.Linear(n_embd, n_embd, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        freqs = 1.0 / (10000.0 ** (
            torch.arange(self.head_dim, dtype=torch.float32) / self.head_dim
        ))
        self.register_buffer("freqs", freqs, persistent=False)

        mask = torch.tril(torch.ones(block_size, block_size))
        self.register_buffer("mask", mask.view(1, 1, block_size, block_size),
                             persistent=False)

    def _rotation(self, positions, device):
        phi = positions.unsqueeze(-1).float() * self.freqs.unsqueeze(0)
        return torch.exp(1j * phi)

    def forward(self, x, start_pos=0):
        B, T, C = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        q_c = torch.complex(q, torch.zeros_like(q))
        k_c = torch.complex(k, torch.zeros_like(k))
        v_c = torch.complex(v, torch.zeros_like(v))

        positions = torch.arange(start_pos, start_pos + T, device=x.device)
        rot = self._rotation(positions, x.device)
        rot = rot.view(1, 1, T, self.head_dim)

        k_rot = k_c * rot
        v_rot = v_c * rot
        q_rot = q_c * rot

        att = q_rot @ k_rot.conj().transpose(-2, -1)
        att_real = att.real / math.sqrt(self.head_dim)

        att_real = att_real.masked_fill(
            self.mask[:, :, :T, :T] == 0, float("-inf")
        )
        att_w = F.softmax(att_real, dim=-1)
        att_w = self.attn_dropout(att_w)

        att_w_c = torch.complex(att_w, torch.zeros_like(att_w))
        out = att_w_c @ v_rot
        out_real = out.real

        out_real = out_real.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.o_proj(out_real))

    @torch.no_grad()
    def verify_reversibility(self, x):
        B, T, C = x.shape
        k = self.k_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k_c = torch.complex(k, torch.zeros_like(k))
        positions = torch.arange(T, device=x.device)
        rot = self._rotation(positions, x.device).view(1, 1, T, self.head_dim)
        k_rot = k_c * rot
        k_rec = k_rot * rot.conj()
        err = (k_rec - k_c).abs().max().item()
        return err


# ═════════════════════════════════════════════════════════════
# FFN using LarmorArchD
# ═════════════════════════════════════════════════════════════
class MiniJervFFN(nn.Module):
    def __init__(self, d_model, d_ff, num_tasks, dropout=0.1, p_min=1.0):
        super().__init__()
        self.gate = LarmorArchD(d_model, d_ff, num_tasks,
                                p_min=p_min, task_bias_mode="fixed")
        self.up = LarmorArchD(d_model, d_ff, num_tasks,
                              p_min=p_min, task_bias_mode="fixed")
        self.down = LarmorArchD(d_ff, d_model, num_tasks,
                                p_min=p_min, task_bias_mode="fixed")
        self.drop = nn.Dropout(dropout)

    def forward(self, x, task_idx=0):
        B, T, C = x.shape
        x_flat = x.reshape(B * T, C)
        x_c = torch.complex(x_flat, torch.zeros_like(x_flat))

        g = self.gate(x_c, task_idx, seq_len=T)
        u = self.up(x_c, task_idx, seq_len=T)
        h = g * u
        y_flat = self.down(h, task_idx, seq_len=T).real
        return self.drop(y_flat.reshape(B, T, C))

    def apply_therma_updates(self):
        self.gate.apply_updates()
        self.up.apply_updates()
        self.down.apply_updates()
    
    def commit_domain(self):
        self.gate.commit_domain()
        self.up.commit_domain()
        self.down.commit_domain()

    def set_p_min(self, v):
        self.gate.p_min = v
        self.up.p_min = v
        self.down.p_min = v

    def get_layers(self):
        return [self.gate, self.up, self.down]


# ═════════════════════════════════════════════════════════════
# Block
# ═════════════════════════════════════════════════════════════
class MiniJervBlock(nn.Module):
    def __init__(self, n_embd, n_head, block_size, num_tasks,
                 dropout=0.1, ffn_mult=4, p_min=1.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MirrorKVAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffn = MiniJervFFN(n_embd, ffn_mult * n_embd, num_tasks,
                               dropout=dropout, p_min=p_min)

    def forward(self, x, task_idx=0, start_pos=0):
        x = x + self.attn(self.ln1(x), start_pos=start_pos)
        x = x + self.ffn(self.ln2(x), task_idx)
        return x


# ═════════════════════════════════════════════════════════════
# GPT
# ═════════════════════════════════════════════════════════════
class MiniJerv(nn.Module):
    def __init__(self, vocab_size, n_layer=6, n_head=6, n_embd=384,
                 block_size=256, num_tasks=1, dropout=0.1, ffn_mult=4,
                 p_min=1.0):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_layer = n_layer
        self.n_embd = n_embd
        self.block_size = block_size
        self.num_tasks = num_tasks

        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            MiniJervBlock(n_embd, n_head, block_size, num_tasks,
                          dropout=dropout, ffn_mult=ffn_mult, p_min=p_min)
            for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight

        self.apply(self._init)
        for pn, p in self.named_parameters():
            if pn.endswith("o_proj.weight") or pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0,
                                std=0.02 / math.sqrt(2 * n_layer))

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, task_idx=0, start_pos=0):
        B, T = idx.shape
        assert T <= self.block_size
        pos = torch.arange(start_pos, start_pos + T, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos % self.block_size))

        for block in self.blocks:
            x = block(x, task_idx, start_pos)

        x = self.ln_f(x)
        if targets is None:
            return self.lm_head(x[:, [-1], :]), None
        logits = self.lm_head(x)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
            ignore_index=-1,
        )
        return logits, loss

    def apply_therma_updates(self):
        for b in self.blocks:
            b.ffn.apply_therma_updates()

    def commit_domain(self):
        for b in self.blocks:
            b.ffn.commit_domain()

    def set_p_min(self, v):
        for b in self.blocks:
            b.ffn.set_p_min(v)

    def get_layers(self):
        out = []
        for b in self.blocks:
            out.extend(b.ffn.get_layers())
        return out

    def diagnostics(self):
        fc = self.blocks[0].ffn.gate
        return {
            "thermal_mag_mean": fc.thermal_mag.mean().item(),
            "thermal_mag_max": fc.thermal_mag.max().item(),
            "thermal_mag_min": fc.thermal_mag.min().item(),
            "C_obs_norm": fc.C_real.norm().item(),
            "C_imag_norm": fc.C_imag.norm().item(),
            "C_do_norm": fc.C_do_real.norm().item(),
            "phase_mem_norm": fc.phase_mem.norm().item(),
            "z_fast_norm": torch.complex(fc.z_fast_real, fc.z_fast_imag).norm().item(),
            "z_fast_imag_norm": fc.z_fast_imag.norm().item(),
        }

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None,
                 task_idx=0, stop_token_id=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            start = max(0, idx.shape[1] - self.block_size)
            logits, _ = self(idx_cond, task_idx=task_idx, start_pos=start)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1)
            idx = torch.cat([idx, nxt], dim=1)
            if stop_token_id is not None and nxt.item() == stop_token_id:
                break
        return idx

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def configure_optimizers(self, wd, lr, betas):
        decay, no_decay = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (decay if p.dim() >= 2 else no_decay).append(p)
        groups = [
            {"params": decay, "weight_decay": wd},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=lr, betas=betas)


# ═════════════════════════════════════════════════════════════
# Data
# ═════════════════════════════════════════════════════════════
def _format_message(msg):
    if not isinstance(msg, dict):
        return ""
    role = msg.get("role", "user")
    content = msg.get("content", "")
    if not isinstance(content, str) or not content.strip():
        return ""
    return f"<|{role}|>{content}<|end|>"


def _extract_text(obj):
    if isinstance(obj, str):
        return obj
    if not isinstance(obj, dict):
        return ""
    if "messages" in obj and isinstance(obj["messages"], list):
        return "".join(_format_message(m) for m in obj["messages"])
    if "role" in obj and "content" in obj:
        return _format_message(obj)
    for k in ["text", "content", "message", "response"]:
        if k in obj and isinstance(obj[k], str):
            return obj[k]
    return "\n".join(v for v in obj.values() if isinstance(v, str))


def load_jsonl(path, max_bytes=20_000_000):
    chunks, total = [], 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = _extract_text(obj)
            if not text:
                continue
            chunks.append(text)
            total += len(text) + 1
            if total >= max_bytes:
                break
    return "\n".join(chunks)


def build_vocab(text):
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    return (torch.tensor([stoi[c] for c in text], dtype=torch.long),
            len(chars), stoi, itos)


def get_batch(data, bs, block_size, device):
    if len(data) <= block_size + 1:
        data = data.repeat(block_size // max(len(data), 1) + 2)
    ix = torch.randint(len(data) - block_size - 1, (bs,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, data, bs, block_size, device, n=30):
    model.eval()
    losses = []
    for _ in range(n):
        x, y = get_batch(data, bs, block_size, device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def get_lr(step, warmup, max_steps, max_lr, min_lr):
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step > max_steps:
        return min_lr
    ratio = (step - warmup) / (max_steps - warmup)
    return min_lr + 0.5 * (1 + math.cos(math.pi * ratio)) * (max_lr - min_lr)


# ═════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", required=True)
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--n-head", type=int, default=6)
    ap.add_argument("--n-embd", type=int, default=384)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--ffn-mult", type=int, default=4)
    ap.add_argument("--p-min", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-interval", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=30)
    ap.add_argument("--log-interval", type=int, default=50)
    ap.add_argument("--max-bytes", type=int, default=20_000_000)
    ap.add_argument("--out-dir", default="runs_mini")
    ap.add_argument("--run-name", default="minijerv")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()

    dev = torch.device(
        "cuda" if (a.device == "auto" and torch.cuda.is_available())
        else (a.device if a.device != "auto" else "cpu")
    )
    print(f"device: {dev}")
    torch.manual_seed(a.seed)

    run_dir = os.path.join(a.out_dir, a.run_name)
    os.makedirs(run_dir, exist_ok=True)
    print(f"run: {run_dir}")

    print(f"loading {a.data_path} ...")
    text = load_jsonl(a.data_path, max_bytes=a.max_bytes)
    print(f"corpus: {len(text):,} chars")
    print(f"sample: {repr(text[:200])}\n")

    ids, vocab_size, stoi, itos = build_vocab(text)
    print(f"vocab size: {vocab_size}")

    split = int(0.95 * len(ids))
    train_ids = ids[:split]
    val_ids = ids[split:]

    model = MiniJerv(
        vocab_size=vocab_size,
        n_layer=a.n_layer, n_head=a.n_head, n_embd=a.n_embd,
        block_size=a.block_size, num_tasks=1, dropout=a.dropout,
        ffn_mult=a.ffn_mult, p_min=a.p_min,
    ).to(dev)
    print(f"params: {model.num_params():,}\n")

    test_x = torch.randn(1, 16, a.n_embd, device=dev)
    err = model.blocks[0].attn.verify_reversibility(test_x)
    print(f"[mirror] inverse-rotation error: {err:.2e}")
    print(f"[mirror] (should be < 1e-6)\n")

    opt = model.configure_optimizers(
        wd=a.weight_decay, lr=a.lr, betas=(0.9, 0.95),
    )

    model.train()
    t0 = time.time()
    best_val = float("inf")
    tokens_per_step = a.batch_size * a.grad_accum * a.block_size

    for step in range(a.steps):
        lr = get_lr(step, a.warmup, a.steps, a.lr, a.min_lr)
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(a.grad_accum):
            x, y = get_batch(train_ids, a.batch_size, a.block_size, dev)
            _, loss = model(x, y)
            (loss / a.grad_accum).backward()
            total += loss.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
        opt.step()
        model.apply_therma_updates()

        if step % a.log_interval == 0:
            dt = time.time() - t0
            tps = (step + 1) * tokens_per_step / max(dt, 1e-6)
            print(f"step {step:>6}  loss={total:.4f}  lr={lr:.2e}  "
                  f"{tps/1000:.2f}k tok/s", flush=True)

        if step > 0 and step % a.eval_interval == 0:
            tr = estimate_loss(model, train_ids, a.batch_size,
                               a.block_size, dev, a.eval_batches)
            vl = estimate_loss(model, val_ids, a.batch_size,
                               a.block_size, dev, a.eval_batches)
            print(f"  [eval @ {step}] train={tr:.4f}  val={vl:.4f}", flush=True)

            diag = model.diagnostics()
            print(f"  [neuron] thermal_mean={diag['thermal_mag_mean']:.3f} "
                  f"max={diag['thermal_mag_max']:.3f} "
                  f"min={diag['thermal_mag_min']:.3f}")
            print(f"  [neuron] C_obs={diag['C_obs_norm']:.3e}  "
                  f"C_imag={diag['C_imag_norm']:.3e}  "
                  f"C_do={diag['C_do_norm']:.3e}")
            print(f"  [neuron] phase_mem={diag['phase_mem_norm']:.4f}  "
                  f"z_fast={diag['z_fast_norm']:.4f}  "
                  f"z_imag={diag['z_fast_imag_norm']:.4f}")

            if vl < best_val:
                best_val = vl
                torch.save({
                    "step": step,
                    "model_state": model.state_dict(),
                    "opt_state": opt.state_dict(),
                    "val_loss": vl,
                    "config": vars(a),
                    "vocab_size": vocab_size,
                    "stoi": stoi,
                }, os.path.join(run_dir, "best.pt"))

    print(f"\nbest_val = {best_val:.4f}")
    print(f"total time: {time.time() - t0:.0f}s")

    model.eval()
    ctx = torch.zeros((1, 1), dtype=torch.long, device=dev)
    out = model.generate(ctx, max_new_tokens=200, temperature=0.8, top_k=40)
    print("\nsample:")
    print("".join(itos[i] for i in out[0].tolist())[:500])


if __name__ == "__main__":
    main()