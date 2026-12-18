# =================================================================
# JERVIS LITE v0.1 — LIVE INFERENCE GRADIO PAGE
# Streaming story completion + live Elbalor neuron telemetry:
#   - Neuron Firing Map   (16 layers x 64 neuron groups, per token)
#   - Causal Graph        (live C_obs + C_do edges, per token)
#   - Telemetry           (thermal state, autonomy gates, C norms,
#                          entropy, Mirror Dimension buffer, GLOBAL
#                          cumulative counters shared by all visitors)
# Usage:
#   python app.py            -> launch server (0.0.0.0:7860)
#   python app.py --smoke 6  -> headless smoke test, then exit
# =================================================================
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys, io, math, time, argparse, threading
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib import cm as mpl_cm
import gradio as gr
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
JERVIS_DIR = os.path.abspath(os.path.join(HERE, "..", "Jervis-Lite_v1"))
sys.path.insert(0, JERVIS_DIR)
import Jervis as JV  # noqa: E402  (model definition: QSA + Elbalor FFN + Eternal KV)

HF_REPO = "ElBalor/jervis-lite-v0.1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =================================================================
# MODEL + TOKENIZER LOAD
# =================================================================
print(f"[jervis-gradio] requested device: {DEVICE}")
if DEVICE == "cuda":
    # driver has been flaky this session — retry before falling back to CPU
    for _attempt in range(3):
        try:
            _t = torch.randn(8, 8, device="cuda"); _ = _t @ _t
            torch.cuda.synchronize(); break
        except Exception as _e:
            print(f"[jervis-gradio] cuda init attempt {_attempt + 1} failed: {_e}")
            torch.cuda.empty_cache()
    else:
        DEVICE = "cpu"
        print("[jervis-gradio] cuda unavailable — falling back to CPU")

def resolve_checkpoint():
    local = os.path.join(JERVIS_DIR, "best", "jervis_lite.pt")
    if os.path.isfile(local):
        print(f"[jervis-gradio] checkpoint: local {local}")
        return local
    print(f"[jervis-gradio] checkpoint: downloading {HF_REPO}/jervis_lite.pt ...")
    from huggingface_hub import hf_hub_download
    return hf_hub_download(HF_REPO, "jervis_lite.pt")

print("[jervis-gradio] loading tokenizer ...")
TOK = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

print("[jervis-gradio] building model ...")
cfg = JV.cfg
MODEL = JV.JervisLite(cfg).to(DEVICE)
CKPT = torch.load(resolve_checkpoint(), map_location="cpu")
MODEL.load_state_dict(CKPT["model"])
MODEL.eval()
CKPT_VAL = CKPT.get("val", float("nan"))
CKPT_STEP = CKPT.get("step", -1)
N_PARAMS = sum(p.numel() for p in MODEL.parameters()) / 1e6
print(f"[jervis-gradio] loaded: {N_PARAMS:.1f}M params | val {CKPT_VAL:.4f} | step {CKPT_STEP}")

# =================================================================
# LIVE STATE — per-layer firing capture (forward hooks on ffn.down)
# ffn.down input = post-necro activation h (1024 complex dims)
# =================================================================
N_LAYERS = cfg.n_layer
N_GROUPS = 64                      # 1024 neurons -> 64 visual groups
FIRE = np.zeros((N_LAYERS, N_GROUPS), dtype=np.float32)


# live gate thresholds (instance attrs of every Elbalor FFN — real runtime knobs)
GATES = {"boredom": 0.05, "overheat": 1.1}


def _apply_gates():
    for blk in MODEL.blocks:
        blk.ffn.boredom_threshold = float(GATES["boredom"])
        blk.ffn.overheat_threshold = float(GATES["overheat"])


def writable_layers():
    """Layers whose autonomy gate allows memory writes right now
    (boring-shit filter + brain-rot shield, exactly as in the paper)."""
    out = []
    with torch.no_grad():
        for li, blk in enumerate(MODEL.blocks):
            ffn = blk.ffn
            if float(ffn.slow_act.mean()) < GATES["boredom"]:
                continue                      # boredom -> psi = 0
            if float(ffn.thermal_mag.max()) > GATES["overheat"]:
                continue                      # overheat -> psi = -1
            out.append(li)
    return out

def _mk_fire_hook(li):
    def hook(module, inputs, output):
        xr, xi = inputs             # ComplexLinear.forward(xr, xi)
        with torch.no_grad():
            mag = (xr[0, -1].float() ** 2 + xi[0, -1].float() ** 2).sqrt()
        FIRE[li] = mag.reshape(N_GROUPS, -1).mean(1).detach().cpu().numpy()
    return hook

for _li, _blk in enumerate(MODEL.blocks):
    _blk.ffn.down.register_forward_hook(_mk_fire_hook(_li))

# GLOBAL telemetry — every visitor sees the shared live counters
GSTATS = {"tokens": 0, "gens": 0, "t0": time.time()}
GLOCK = threading.Lock()

def _fmt_uptime(s):
    s = int(s); h, s = divmod(s, 3600); m, s = divmod(s, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def global_stats_md():
    with GLOCK:
        t, g = GSTATS["tokens"], GSTATS["gens"]
    up = _fmt_uptime(time.time() - GSTATS["t0"])
    return (f"**GLOBAL LIVE** — tokens generated (all visitors): **{t:,}** · "
            f"generations: **{g}** · uptime: **{up}**")

# =================================================================
# RENDERERS  (per-token images)
# =================================================================
def _fig_to_np(fig):
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return buf

def render_firing():
    fig, ax = plt.subplots(figsize=(7.4, 3.4), dpi=80, facecolor="#050510")
    ax.set_facecolor("#050510")
    vmax = max(float(FIRE.max()), 1e-6)
    ax.imshow(FIRE, aspect="auto", cmap="magma", vmin=0.0, vmax=vmax,
              interpolation="nearest", origin="lower")
    ax.set_xlabel("neuron group (64 of 1024)", color="#888", fontsize=8)
    ax.set_ylabel("layer", color="#888", fontsize=8)
    ax.set_title(f"NEURON FIRING MAP — last token |a| (vmax {vmax:.3f})",
                 color="#ffcc88", fontsize=9)
    ax.tick_params(colors="#666", labelsize=7)
    fig.tight_layout(pad=0.4)
    return _fig_to_np(fig)

def render_graph(layer):
    ffn = MODEL.blocks[layer].ffn
    with torch.no_grad():
        C = (torch.complex(ffn.C_real, ffn.C_imag)
             + torch.complex(ffn.C_do_real, ffn.C_do_imag)).cpu().numpy()
    mag = np.abs(C); phase = np.angle(C)
    n = C.shape[0]
    flat = [(i, j, mag[i, j], phase[i, j])
            for i in range(n) for j in range(n) if i != j and mag[i, j] > 0]
    flat.sort(key=lambda t: t[2], reverse=True)
    top = flat[:40]   # relative widths — inference-time C lives at ~1e-7 magnitude
    sal = np.sqrt((C.real ** 2 + C.imag ** 2).sum(0))
    sal_n = (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)

    fig, ax = plt.subplots(figsize=(4.8, 4.8), dpi=80, facecolor="#050510")
    ax.set_facecolor("#050510")
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = np.stack([np.cos(ang), np.sin(ang)], 1)
    if top:
        segs = [([pos[i], pos[j]]) for i, j, _, _ in top]
        cols = [plt.cm.twilight((p + np.pi) / (2 * np.pi)) for _, _, _, p in top]
        lws = [0.4 + 2.2 * (w / top[0][2]) for _, _, w, _ in top]
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=lws,
                                         alpha=0.55, zorder=1))
    sc = ax.scatter(pos[:, 0], pos[:, 1], s=24 + sal_n * 340, c=sal_n,
                    cmap="cool", edgecolors="#44aaff", linewidths=0.7, zorder=10)
    ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"CAUSAL GRAPH — layer {layer} (C_obs+C_do), top {len(top)} edges",
                 color="#aaccff", fontsize=9)
    fig.tight_layout(pad=0.2)
    return _fig_to_np(fig)

def telemetry_md(n_tok, last_txt, ent, tok_s, thermal, slow, cn_obs, cn_do,
                 bored, over, mirror, layer_heat):
    writ = writable_layers()
    writ_s = ("none (boredom/overheat gates closed — C stands still)"
              if not writ else
              "growing: " + ", ".join(f"L{i}" for i in writ))
    return (
        f"```\n"
        f" token        {n_tok:>4}   last: {last_txt!r}\n"
        f" entropy      {ent:6.3f}   speed: {tok_s:5.2f} tok/s\n"
        f" thermal mean {thermal[0]:.4f}  max {thermal[1]:.4f}  (hottest: layer {layer_heat})\n"
        f" slow_act mean {slow:.4f}  gates: bored={bored}/16  overheat={over}/16\n"
        f" |C_obs| mean {cn_obs:.3e}  |C_do| mean {cn_do:.3e}\n"
        f" causal write {writ_s}\n"
        f" mirror dim   {mirror:>5} entries (Eternal KV buffer)\n"
        f" mode         {'ADAPTIVE (inference-time memory writes)' if ADAPTIVE['on'] else 'STATIC (pure inference)'}\n"
        f"```"
    )

# =================================================================
# GENERATION LOOP (streaming, per-token yields)
# =================================================================
ADAPTIVE = {"on": False}
GENLOCK = threading.Lock()
BLK = cfg.block_size

def _set_adaptive(on):
    ADAPTIVE["on"] = bool(on)
    for blk in MODEL.blocks:
        blk.ffn.inference_learning = bool(on)

def _retrieve_step(step):
    """Eternal KV retrieval bookkeeping for one step (mirror of model.generate_with_eternal_kv)."""
    next_tag = int(MODEL.blocks[0].ffn.mirror_next_tag.item())
    if step > 0 and step % cfg.gen_retrieve_every == 0:
        first_ffn = MODEL.blocks[0].ffn
        if first_ffn.mirror_tags.numel() > 0:
            recent = first_ffn.mirror_tags[-cfg.gen_retrieve_tags:].tolist()
            MODEL.clear_retrieved()
            d_k = cfg.d_model // cfg.n_head
            for li, blk in enumerate(MODEL.blocks):
                rk, rki, rv, rvi = blk.ffn.recover_from_buffer(recent)
                if rk is not None:
                    S = rk.shape[0]
                    MODEL.set_retrieved(li, (rk.view(S, cfg.n_head, d_k),
                                             rki.view(S, cfg.n_head, d_k),
                                             rv.view(S, cfg.n_head, d_k),
                                             rvi.view(S, cfg.n_head, d_k)))
        else:
            MODEL.clear_retrieved()
    else:
        MODEL.clear_retrieved()
    return next_tag

def _graduate_if_needed(ids, next_tag):
    W = BLK
    if ids.shape[1] > W:
        old_pos = ids.shape[1] - W - 1
        old_tok = ids[0, old_pos].item()
        with torch.no_grad():
            emb = MODEL.embed(torch.tensor([[old_tok]], device=ids.device))[0, 0]
        k_r = emb.unsqueeze(0); k_i = torch.zeros_like(k_r)
        v_r = emb.unsqueeze(0); v_i = torch.zeros_like(v_r)
        tag = torch.tensor([next_tag])
        for blk in MODEL.blocks:
            blk.ffn.graduate_to_buffer(k_r, k_i, v_r, v_i, tag)
        next_tag += 1
    return next_tag

def _telemetry_frame(probs, n_tok, tok_s):
    with torch.no_grad():
        therm = torch.stack([b.ffn.thermal_mag for b in MODEL.blocks])
        slow = torch.stack([b.ffn.slow_act for b in MODEL.blocks])
        cn_obs = torch.stack([torch.complex(b.ffn.C_real, b.ffn.C_imag).norm()
                              for b in MODEL.blocks])
        cn_do = torch.stack([torch.complex(b.ffn.C_do_real, b.ffn.C_do_imag).norm()
                             for b in MODEL.blocks])
        t_mean = float(therm.mean()); t_max, t_arg = float(therm.max()), int(therm.argmax())
        s_mean = float(slow.mean())
        bored = int((slow.mean(1) < cfg.boredom_threshold).sum())
        over = int((therm.max(1).values > cfg.overheat_threshold).sum())
        mirror = int(MODEL.blocks[0].ffn.mirror_keys_r.shape[0])
    ent = float(-(probs * (probs + 1e-12).log()).sum())
    return (t_mean, t_max, t_arg // therm.shape[1]), s_mean, \
        float(cn_obs.mean()), float(cn_do.mean()), bored, over, mirror, ent

def run_generation(prompt, max_new, temperature, top_k, adaptive, eternal, layer, seed,
                   boredom=None, overheat=None):
    if not GENLOCK.acquire(blocking=False):
        yield ("[busy] another generation is running — one at a time keeps the shared "
               "neural state coherent. Try again in a moment.", None, None,
               global_stats_md(), global_stats_md())
        return
    try:
        prompt = (prompt or "").strip() or "Once upon a time"
        if seed is not None and int(seed) >= 0:
            torch.manual_seed(int(seed))
        ids = TOK.encode(prompt, return_tensors="pt").to(DEVICE)
        ids = ids[:, -BLK:]
        _set_adaptive(bool(adaptive))
        if boredom is not None:
            GATES["boredom"] = float(boredom)
        if overheat is not None:
            GATES["overheat"] = float(overheat)
        _apply_gates()
        use_eternal = bool(eternal)
        next_tag = int(MODEL.blocks[0].ffn.mirror_next_tag.item())
        t_start = time.time()
        last_txt, ent, n_tok = "", 0.0, 0
        # initial frame (prompt state)
        yield (TOK.decode(ids[0], skip_special_tokens=True), render_firing(),
               render_graph(int(layer)), global_stats_md(), global_stats_md())
        for step in range(int(max_new)):
            cond = ids[:, -BLK:]
            if use_eternal:
                next_tag = _retrieve_step(step)
            ctx = torch.enable_grad() if ADAPTIVE["on"] else torch.no_grad()
            with ctx:
                logits = MODEL(cond)[:, -1, :] / max(float(temperature), 1e-4)
            logits = logits.detach().float()
            k = int(top_k)
            if k > 0:
                v, _ = torch.topk(logits, k)
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = torch.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1)
            ids = torch.cat([ids, nxt], dim=1)
            if use_eternal:
                next_tag = _graduate_if_needed(ids, next_tag)
                if ids.shape[1] > BLK:
                    ids = ids[:, -BLK:]
            n_tok += 1
            with GLOCK:
                GSTATS["tokens"] += 1
            try:
                last_txt = TOK.decode([int(nxt[0, 0])], skip_special_tokens=True)
            except Exception:
                last_txt = "?"
            tok_s = n_tok / max(time.time() - t_start, 1e-6)
            (t_mean, t_max, t_heat), s_mean, cn_obs, cn_do, bored, over, mirror, ent = \
                _telemetry_frame(probs, n_tok, tok_s)
            full_txt = TOK.decode(ids[0], skip_special_tokens=True)
            yield (full_txt, render_firing(), render_graph(int(layer)),
                   telemetry_md(n_tok, last_txt, ent, tok_s,
                                (t_mean, t_max), s_mean, cn_obs, cn_do,
                                bored, over, mirror, t_heat),
                   global_stats_md())
            if int(nxt[0, 0]) == TOK.eos_token_id:
                break
        MODEL.clear_retrieved()
        with GLOCK:
            GSTATS["gens"] += 1
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        _set_adaptive(False)
        yield ("[CUDA OOM] adaptive mode disabled (grad-enabled passes need more VRAM) "
               "- re-run with the adaptive checkbox off.", None, None,
               global_stats_md(), global_stats_md())
    finally:
        GENLOCK.release()

# =================================================================
# UI
# =================================================================
EXAMPLES = [
    ["Once upon a time"],
    ["Once upon a time, in a village by the river,"],
    ["The little girl"],
    ["A boy named Tom"],
    ["The old king had three sons and"],
    ["There was a dragon who was afraid of fire"],
    ["### Instruction:\nWho are you?\n### Response:\n"],
    ["### Instruction:\nWho created you?\n### Response:\n"],
    ["### Instruction:\nWhat is an Elbalor Neuron?\n### Response:\n"],
]

CSS = "#warning{border-left:4px solid #ff5555;padding:8px 14px;background:#1a0a0a}"

# default causal-graph layer = first layer whose autonomy gate allows writes
_WRIT = writable_layers()
DEFAULT_LAYER = _WRIT[0] if _WRIT else N_LAYERS // 2
print(f"[jervis-gradio] autonomy gates open on layers: {_WRIT or 'none'}")

with gr.Blocks(title="Jervis Lite v0.1 — live neural telemetry", css=CSS,
               theme=gr.themes.Soft(primary_hue="orange")) as demo:
    gr.Markdown(f"""# JERVIS LITE v0.1 — live neural telemetry
**{302:.0f}M-nominal-parameter language model, trained from scratch** ({N_PARAMS:.0f}M unique weights,
output head tied to the embedding) with Quantum Self-Attention, the Elbalor Neuron (Architecture D),
Eternal KV / Mirror Dimension and Pearl rungs 1–3.
Best validation loss **{CKPT_VAL:.4f}** (step {CKPT_STEP}), Kaggle T4, ~10h.

<div id="warning">
<b>This is NOT a chat assistant.</b> Jervis is a <b>text-completion / story model</b> (TinyStories).
Give it a <b>story opening</b> like <i>"Once upon a time"</i> and it continues the tale.
It does not follow instructions, hold conversations, or answer questions.
The persona <code>### Instruction: ... ### Response:</code> blocks below are memorized trivia, not chat.
</div>""")
    gr.Markdown(global_stats_md())
    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Textbox(label="Prompt (story opening)", value="Once upon a time",
                                lines=3, placeholder="Once upon a time ...")
            gr.Examples(examples=EXAMPLES, inputs=prompt, label="Pre-prompts — click to fill")
            with gr.Accordion("Generation", open=False):
                max_new = gr.Slider(16, 256, value=120, step=8, label="max new tokens")
                temperature = gr.Slider(0.1, 1.5, value=0.8, step=0.05, label="temperature")
                top_k = gr.Slider(0, 100, value=50, step=5, label="top-k (0 = off)")
                layer = gr.Slider(0, N_LAYERS - 1, value=DEFAULT_LAYER, step=1,
                                  label="causal-graph layer")
                seed = gr.Number(value=-1, label="seed (-1 = random)")
            with gr.Row():
                adaptive = gr.Checkbox(value=True,
                    label="ADAPTIVE — inference-time memory writes (thermal + C update live)")
                eternal = gr.Checkbox(value=False,
                    label="Eternal KV (Mirror Dimension retrieval)")
            with gr.Accordion("Autonomy gates (open them to watch C grow)", open=False):
                gr.Markdown("Paper defaults are boredom 0.25 / overheat 0.95 — at those values every "
                            "layer of this checkpoint is bored or overheated and C stands still. "
                            "Lower boredom / raise overheat to open the gates; the gates themselves "
                            "stay live (raise the boredom slider mid-run and writes stop).")
                boredom = gr.Slider(0.0, 0.30, value=0.05, step=0.01,
                                    label="boredom threshold (psi=0 below)")
                overheat = gr.Slider(0.5, 1.5, value=1.10, step=0.05,
                                     label="overheat threshold (psi=-1 above)")
            run_btn = gr.Button("SUMMON JERVIS", variant="primary")
        with gr.Column(scale=2):
            out_txt = gr.Textbox(label="Completion (streaming)", lines=14,
                                 show_copy_button=True)
            with gr.Row():
                fire_img = gr.Image(label="Neuron Firing Map (per token)",
                                    type="numpy", height=330)
                graph_img = gr.Image(label="Causal Graph (live C_obs + C_do)",
                                     type="numpy", height=330)
            tel_md = gr.Markdown(label="Telemetry")
            glob_md = gr.Markdown()
    run_btn.click(run_generation,
                  inputs=[prompt, max_new, temperature, top_k, adaptive, eternal,
                          layer, seed, boredom, overheat],
                  outputs=[out_txt, fire_img, graph_img, tel_md, glob_md])
    prompt.submit(run_generation,
                  inputs=[prompt, max_new, temperature, top_k, adaptive, eternal,
                          layer, seed, boredom, overheat],
                  outputs=[out_txt, fire_img, graph_img, tel_md, glob_md])

# =================================================================
# SMOKE TEST + ENTRYPOINT
# =================================================================
def smoke(n_tokens):
    print("[smoke] generating ...")
    outs = list(run_generation("Once upon a time", n_tokens, 0.8, 50,
                               True, False, 8, 42, 0.05, 1.10))
    print(f"[smoke] yields: {len(outs)}")
    txt, fire, graph, tel, glob = outs[-1]
    print("[smoke] completion:", repr(txt[:200]))
    os.makedirs("C:/tmp", exist_ok=True)
    if fire is not None:
        plt.imsave("C:/tmp/jervis_smoke_fire.png", fire)
    if graph is not None:
        plt.imsave("C:/tmp/jervis_smoke_graph.png", graph)
    print("[smoke] telemetry:\n", tel)
    print("[smoke] global:\n", glob)
    assert len(outs) >= 2 and fire is not None and graph is not None
    assert isinstance(txt, str) and len(txt) > 0
    cn = torch.complex(MODEL.blocks[8].ffn.C_real, MODEL.blocks[8].ffn.C_imag).norm().item()
    print(f"[smoke] post-gen |C_obs| layer 8: {cn:.3e}")
    assert cn > 0, "adaptive writes did not update C — gates or write path broken"
    print("SMOKE OK")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=0, help="headless smoke test, N tokens")
    ap.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", 7860)))
    args = ap.parse_args()
    if args.smoke > 0:
        smoke(args.smoke)
        sys.exit(0)
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
                server_port=args.port, show_error=True, favicon_path=None)
