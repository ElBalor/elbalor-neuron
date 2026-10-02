"""Elbàlor + QSA pretrain. Freeze disabled. Scaled for 4GB GPU."""

import argparse, json, math, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2Tokenizer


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
        dr_dz = 0.5 * (z.conj() / r); dr_dz_conj = 0.5 * (z / r)
        z_safe = torch.where(z.abs() < 1e-6,
                             torch.complex(torch.full_like(z.real, 1e-6),
                                           torch.zeros_like(z.imag)), z)
        dtheta_dz = 1.0 / (2.0j * z_safe)
        dtheta_dz_conj = -1.0 / (2.0j * z_safe.conj())
        dy_dz = da_dm * dm_dr * dr_dz + da_dtheta * dtheta_dz
        dy_dzbar = da_dm * dm_dr * dr_dz_conj + da_dtheta * dtheta_dz_conj
        return go * torch.conj(dy_dz) + torch.conj(go) * dy_dzbar, None


class ArchD_STDP_Linear(nn.Module):
    def __init__(self, in_features, out_features, num_tasks,
                 stiffness=10.0, decay=0.999, tau_freeze=0.3,
                 phi_phase=0.999, p_min=0.0,
                 lr_attack=0.1, attack_threshold=1e-3, defensive_boost=0.01,
                 psi_C=0.005, phi_C=0.99, C_cap=0.5,
                 T_low=0.2, T_high=0.7, tau=0.05):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.cfloat))
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.cfloat))
        nn.init.xavier_uniform_(self.weight.real, gain=1.0)
        nn.init.zeros_(self.weight.imag)
        self.register_buffer("thermal_mag", torch.zeros(out_features))
        self.register_buffer("thermal_phase", torch.zeros(out_features))
        self.register_buffer("phase_mem", torch.zeros(out_features))
        self.register_buffer("fast_act", torch.zeros(out_features))
        self.register_buffer("slow_act", torch.zeros(out_features))
        self.register_buffer("delta_smooth", torch.zeros(out_features))
        self.small_dim = max(1, min(32, out_features // 4))
        self.register_buffer("C_real", torch.zeros(self.small_dim, self.small_dim))
        self.register_buffer("C_imag", torch.zeros(self.small_dim, self.small_dim))
        self.C_proj_in = nn.Linear(out_features, self.small_dim, bias=False)
        self.C_proj_out = nn.Linear(self.small_dim, out_features, bias=False)
        nn.init.xavier_uniform_(self.C_proj_in.weight, gain=0.1)
        nn.init.zeros_(self.C_proj_out.weight)
        self.register_buffer("z_fast_real", torch.zeros(out_features))
        self.register_buffer("z_fast_imag", torch.zeros(out_features))
        self.register_buffer("z_slow_real", torch.zeros(out_features))
        self.register_buffer("z_slow_imag", torch.zeros(out_features))
        self.register_buffer("time_counter", torch.tensor(0.0))
        self.task_biases = nn.ParameterList([
            nn.Parameter(torch.zeros(out_features, dtype=torch.cfloat))
            for _ in range(num_tasks)])
        for t in range(num_tasks):
            nn.init.xavier_uniform_(self.task_biases[t].real.unsqueeze(0), gain=0.1)
        self.stiffness = stiffness; self.decay = decay; self.tau_freeze = tau_freeze
        self.phi_phase = phi_phase; self.p_min = p_min
        self.lr_attack = lr_attack; self.attack_threshold = attack_threshold
        self.defensive_boost = defensive_boost
        self.psi_C = psi_C; self.phi_C = phi_C; self.C_cap = C_cap
        self.T_low, self.T_high, self.tau = T_low, T_high, tau
        self._pending_phase_mem = None; self._pending_mag = None

    def forward(self, x, task_idx=0):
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
                act = a.detach().abs().mean(dim=0)
                current = torch.complex(act * math.cos(ph), act * math.sin(ph))
                zf = torch.complex(self.z_fast_real, self.z_fast_imag)
                zs = torch.complex(self.z_slow_real, self.z_slow_imag)
                zf = 0.9 * zf + 0.1 * current
                zs = 0.95 * zs + 0.05 * current
                dz = zf - zs
                self.z_fast_real.copy_(zf.real); self.z_fast_imag.copy_(zf.imag)
                self.z_slow_real.copy_(zs.real); self.z_slow_imag.copy_(zs.imag)
                fn = 0.9 * self.fast_act + 0.1 * act
                sn = 0.95 * self.slow_act + 0.05 * act
                ds = 0.99 * self.delta_smooth + 0.01 * (fn - sn)
                self.fast_act.copy_(fn); self.slow_act.copy_(sn); self.delta_smooth.copy_(ds)
                nm = self.decay * self.thermal_mag + (1.0 - self.decay) * torch.tanh(act)
                self.thermal_mag.copy_(nm)
                pp = torch.exp(-self.stiffness * self.thermal_mag)
                ip = torch.atan2(z.imag, z.real).mean(dim=0)
                pd = torch.atan2(torch.sin(ip - self.thermal_phase),
                                 torch.cos(ip - self.thermal_phase))
                self.thermal_phase.copy_(self.thermal_phase + (1.0 - self.decay) * pd * pp)
                warmth = (torch.sigmoid((self.thermal_mag - self.T_low) / self.tau)
                          * torch.sigmoid((self.T_high - self.thermal_mag) / self.tau))
                gated = dz * (warmth * dz.abs())
                W = self.C_proj_in.weight
                dzr = torch.matmul(W, gated.real) - torch.matmul(W, gated.imag)
                dzi = torch.matmul(W, gated.real) + torch.matmul(W, gated.imag)
                dzc = torch.complex(dzr, dzi)
                dC = torch.outer(dzc, dzc.conj())
                C = torch.complex(self.C_real, self.C_imag)
                cn = (C.real ** 2 + C.imag ** 2).sum(dim=0).sqrt()
                fm = (cn <= 0.1).float(); m2 = torch.outer(fm, fm)
                ov = torch.vdot(C.flatten(), dC.flatten()) / \
                     (torch.vdot(C.flatten(), C.flatten()).real + 1e-8)
                dCo = dC - ov * C * m2
                nC = C + m2 * (self.psi_C * dCo - (1.0 - self.phi_C) * C)
                n = nC.norm()
                if n > self.C_cap: nC = nC * (self.C_cap / (n + 1e-8))
                self.C_real.copy_(nC.real); self.C_imag.copy_(nC.imag)

        a_small = self.C_proj_in(a.real) + 0j
        C = torch.complex(self.C_real, self.C_imag)
        a = a + self.C_proj_out(torch.matmul(a_small, C).real)

        if self.training:
            def hook(grad):
                acc = grad * p.unsqueeze(0)
                blk = grad * (1.0 - p.unsqueeze(0))
                bm = blk.norm(dim=0).clamp(min=1e-6)
                pu = self.lr_attack * torch.tanh(bm)
                self._pending_phase_mem = torch.remainder(
                    self.phi_phase * self.phase_mem + pu + math.pi, 2*math.pi) - math.pi
                dsig = (torch.sigmoid((self.thermal_mag - 0.5) * 10.0)
                        * torch.sigmoid((bm - self.attack_threshold) * 1000.0))
                self._pending_mag = torch.clamp(
                    self.thermal_mag + self.defensive_boost * dsig, max=1.0)
                return acc
            z.register_hook(hook)
        return a

    def apply_updates(self):
        with torch.no_grad():
            if self._pending_phase_mem is not None:
                self.phase_mem.copy_(self._pending_phase_mem); self._pending_phase_mem = None
            if self._pending_mag is not None:
                self.thermal_mag.copy_(self._pending_mag); self._pending_mag = None


class ComplexLinear(nn.Module):
    def __init__(self, i, o, bias=False, init_scale=0.1):
        super().__init__()
        self.fc_r = nn.Linear(i, o, bias=bias)
        self.fc_i = nn.Linear(i, o, bias=bias)
        nn.init.xavier_uniform_(self.fc_r.weight, gain=init_scale)
        nn.init.zeros_(self.fc_i.weight)
    def forward(self, xr, xi):
        return self.fc_r(xr) - self.fc_i(xi), self.fc_r(xi) + self.fc_i(xr)


class QSAAttention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        assert d % h == 0
        self.h = h; self.dk = d // h
        self.wq = ComplexLinear(d, d); self.wk = ComplexLinear(d, d)
        self.wv = ComplexLinear(d, d); self.wo = ComplexLinear(d, d)
        self.res = 0.9
    def forward(self, x):
        B, T, C = x.shape
        xr, xi = x, torch.zeros_like(x)
        qr, qi = self.wq(xr, xi); kr, ki = self.wk(xr, xi); vr, vi = self.wv(xr, xi)
        def R(t): return t.view(B, T, self.h, self.dk).transpose(1, 2)
        qr, qi, kr, ki, vr, vi = map(R, (qr, qi, kr, ki, vr, vi))
        Sr = torch.einsum('bhqd,bhkd->bhqk', qr, kr) + torch.einsum('bhqd,bhkd->bhqk', qi, ki)
        Si = torch.einsum('bhqd,bhkd->bhqk', qi, kr) - torch.einsum('bhqd,bhkd->bhqk', qr, ki)
        m = torch.tril(torch.ones(T, T, device=x.device, dtype=x.dtype)).view(1,1,T,T)
        Sr = Sr * m; Si = Si * m
        N = torch.sqrt(Sr**2 + Si**2 + 1e-8)
        ar = Sr / (N * math.sqrt(self.dk)); ai = Si / (N * math.sqrt(self.dk))
        orr = torch.einsum('bhqk,bhkd->bhqd', ar, vr) - torch.einsum('bhqk,bhkd->bhqd', ai, vi)
        oii = torch.einsum('bhqk,bhkd->bhqd', ar, vi) + torch.einsum('bhqk,bhkd->bhqd', ai, vr)
        orr = orr.transpose(1,2).contiguous().view(B,T,C)
        oii = oii.transpose(1,2).contiguous().view(B,T,C)
        orr, oii = self.wo(orr, oii)
        return x + self.res * orr


class LogBornHead(nn.Module):
    def __init__(self, d_model, vocab_size, eps=1e-6, clamp=50.0):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size, bias=False)
        self.eps = eps; self.clamp = clamp
        nn.init.xavier_uniform_(self.proj.weight, gain=0.1)
    def forward(self, hc):
        mag_sq = hc.real ** 2 + hc.imag ** 2 + self.eps
        return self.proj(torch.log(mag_sq)).clamp(-self.clamp, self.clamp)


def spectral_clamp(module, gamma=1.0, max_iter=5):
    for child in module.modules():
        if isinstance(child, ComplexLinear):
            for name in ["fc_r", "fc_i"]:
                W = getattr(child, name).weight.data
                u = torch.randn(W.size(0), device=W.device)
                v = torch.randn(W.size(1), device=W.device)
                for _ in range(max_iter):
                    v = torch.mv(W.t(), u); v = v / (v.norm() + 1e-8)
                    u = torch.mv(W, v); u = u / (u.norm() + 1e-8)
                sigma = u.norm()
                if sigma > gamma:
                    W.mul_(gamma / sigma)


class ElbalorFFN(nn.Module):
    def __init__(self, d, f):
        super().__init__()
        self.fc1 = nn.Linear(d, f); self.fc2 = nn.Linear(f, d)
        # p_min=1.0 disables freeze for pretrain. Set to 0.0 for continual learning.
        self.neuron = ArchD_STDP_Linear(f, f, 1, p_min=1.0)
        self.res = 0.9
    def forward(self, x, t=0):
        B, T, _ = x.shape
        h = self.fc1(x)
        h_flat = h.reshape(B * T, -1)
        hc = torch.complex(h_flat, torch.zeros_like(h_flat))
        a_out = self.neuron(hc, t)
        out = a_out.real.reshape(B, T, -1)
        return x + self.res * self.fc2(out)
    def apply_updates(self):
        self.neuron.apply_updates()


def project_ortho(model, eps=1e-6):
    for _, p in model.named_parameters():
        if p.grad is not None and p.is_complex() and p.dim() >= 2:
            W, G = p.data, p.grad.data
            n = torch.sum(W.abs()**2, dim=1, keepdim=True) + eps
            proj = torch.sum((W.conj() * G).real, dim=1, keepdim=True) / n
            p.grad.data = G - proj * W


class Block(nn.Module):
    def __init__(self, d, h, ffn):
        super().__init__()
        self.n1 = nn.LayerNorm(d); self.attn = QSAAttention(d, h)
        self.n2 = nn.LayerNorm(d); self.ffn = ffn
    def forward(self, x, t=0):
        x = self.attn(self.n1(x))
        return self.ffn(self.n2(x), t)


class Jervis(nn.Module):
    def __init__(self, v, d, h, L, f, bs):
        super().__init__()
        self.tok = nn.Embedding(v, d); self.pos = nn.Embedding(bs, d)
        self.blocks = nn.ModuleList([Block(d, h, ElbalorFFN(d, f)) for _ in range(L)])
        self.nf = nn.LayerNorm(d)
        self.head = LogBornHead(d, v)
        self.bs = bs
    def forward(self, x, y=None, t=0):
        B, T = x.shape
        h = self.tok(x) + self.pos(torch.arange(T, device=x.device))
        for b in self.blocks: h = b(h, t)
        h = self.nf(h)
        hc = torch.complex(h, torch.zeros_like(h))
        logits = self.head(hc)
        if y is None: return logits, None
        return logits, F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
    def apply_therma_updates(self):
        for b in self.blocks: b.ffn.apply_updates()


def read_texts(paths):
    out = []
    for path in paths:
        if not path or not os.path.exists(path):
            print(f"  [skip] {path}"); continue
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line: continue
            try: o = json.loads(line)
            except: continue
            if "messages" in o:
                out.append("\n".join(f"{m.get('role','')}: {m.get('content','')}" for m in o["messages"]))
            elif "text" in o: out.append(o["text"])
            elif "content" in o: out.append(o["content"])
            elif "prompt" in o and "completion" in o:
                out.append(f"{o['prompt']}\n{o['completion']}")
    return out


class Packed(Dataset):
    def __init__(self, texts, tok, bs):
        ids = []
        for t in texts:
            ids.extend(tok.encode(t, add_special_tokens=False))
            ids.append(tok.eos_token_id)
        self.ids = torch.tensor(ids, dtype=torch.long)
        self.bs = bs
        self.n = len(self.ids) // (bs + 1)
        self.ids = self.ids[: self.n * (bs + 1)]
        print(f"  tokens={len(self.ids)}  blocks={self.n}")
    def __len__(self): return self.n
    def __getitem__(self, i):
        s = i * (self.bs + 1); c = self.ids[s:s+self.bs+1]
        return c[:-1], c[1:]


@torch.no_grad()
def eval_loss(m, dl, dev, mx=20):
    m.eval(); tot, n = 0.0, 0
    for i, (x, y) in enumerate(dl):
        if i >= mx: break
        x, y = x.to(dev), y.to(dev)
        _, l = m(x, y); tot += l.item(); n += 1
    m.train(); return tot / max(n, 1)


def train(m, tr, va, dev, ep, lr):
    opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9)
    total = ep * len(tr)
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=total, pct_start=0.05)
    st = 0; t0 = time.time()
    for e in range(ep):
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            _, l = m(x, y); l.backward()
            project_ortho(m)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            m.apply_therma_updates()
            spectral_clamp(m, gamma=1.0)
            sch.step(); st += 1
            if st % 20 == 0:
                print(f"  step {st} loss={l.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
        v = eval_loss(m, va, dev)
        print(f"  epoch {e+1}/{ep} val_loss={v:.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data1", default=r"C:\Users\Heylel Yaka\Desktop\GRIMOIRE\datasets\reasoning\openai_reasoning.jsonl")
    ap.add_argument("--data2", default=r"C:\Users\Heylel Yaka\Desktop\GRIMOIRE\project-ultron\chat_conversations.jsonl")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--ffn-dim", type=int, default=1536)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {dev}")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    if dev.type == "cuda": torch.cuda.manual_seed_all(a.seed)

    texts = read_texts([a.data1, a.data2])
    print(f"loaded {len(texts)} texts")
    tok = GPT2Tokenizer.from_pretrained("gpt2"); tok.pad_token = tok.eos_token
    ds = Packed(texts, tok, a.block_size)
    n = len(ds); nv = max(1, n//20); nt = n - nv
    tr_ds, va_ds = torch.utils.data.random_split(ds, [nt, nv],
        generator=torch.Generator().manual_seed(a.seed))
    tr = DataLoader(tr_ds, a.batch_size, shuffle=True, drop_last=True,
                    generator=torch.Generator().manual_seed(a.seed))
    va = DataLoader(va_ds, a.batch_size, shuffle=False)

    model = Jervis(tok.vocab_size, a.d_model, a.n_heads, a.n_layers,
                   a.ffn_dim, a.block_size).to(dev)
    print(f"params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"VRAM allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    train(model, tr, va, dev, a.epochs, a.lr)