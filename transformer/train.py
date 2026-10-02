"""
Train a nanoGPT with Elbàlor FFN on a local JSONL corpus.

AdamW, p_min=1.0 — base pretraining. Standard LM training.

Handles two JSONL formats:
    {"messages": [{"role": "user", "content": "..."}, ...]}   (chat)
    {"text": "..."}                                            (plain)
    {"content": "..."}                                         (fallback)

Usage:
    python train.py --data-path path.jsonl --use-elbalor --steps 1000 --device cuda
    python train.py --data-path path.jsonl --no-elbalor  --steps 1000 --device cuda
"""

import argparse, os, math, time, json
import torch
import torch.nn.functional as F

from gpt import GPT


# ─────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────
TEXT_KEYS = ["text", "content", "message", "response", "story",
             "body", "input", "prompt", "completion"]


def _format_message(msg):
    """Convert one message dict to a 'ROLE: content' string."""
    if not isinstance(msg, dict):
        return ""
    role = msg.get("role", "user")
    content = msg.get("content", "")
    if not isinstance(content, str) or not content.strip():
        return ""
    return f"<|{role}|>{content}<|end|>"


def _extract_text(obj):
    """Extract text from a JSONL line. Handles chat format and plain text."""
    if isinstance(obj, str):
        return obj

    if not isinstance(obj, dict):
        return ""

    # Chat format: {"messages": [{"role": ..., "content": ...}, ...]}
    if "messages" in obj and isinstance(obj["messages"], list):
        parts = [_format_message(m) for m in obj["messages"]]
        parts = [p for p in parts if p]
        return "".join(parts)

    # Plain role/content: {"role": "assistant", "content": "..."}
    if "role" in obj and "content" in obj:
        return _format_message(obj)

    # Flat key lookup
    for key in TEXT_KEYS:
        if key in obj and isinstance(obj[key], str):
            return obj[key]

    # Fallback: concatenate every string value
    parts = [v for v in obj.values() if isinstance(v, str)]
    return "\n".join(parts)


def load_jsonl(path, max_bytes=20_000_000):
    """Read JSONL until max_bytes of text accumulate. Return raw text."""
    chunks = []
    total = 0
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
    chars = sorted(list(set(text)))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    return ids, len(chars), stoi, itos


def get_batch(data, block_size, batch_size, device):
    if len(data) <= block_size + 1:
        data = data.repeat(block_size // max(len(data), 1) + 2)
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


@torch.no_grad()
def estimate_loss(model, data, block_size, batch_size, device, n_batches=50):
    model.eval()
    losses = []
    for _ in range(n_batches):
        x, y = get_batch(data, block_size, batch_size, device)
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
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (max_lr - min_lr)


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    # model
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--n-head", type=int, default=6)
    ap.add_argument("--n-embd", type=int, default=384)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--ffn-mult", type=int, default=4)
    # elbalor
    ap.add_argument("--use-elbalor", action="store_true", default=True)
    ap.add_argument("--no-elbalor", dest="use_elbalor", action="store_false")
    ap.add_argument("--p-min", type=float, default=1.0)
    # training
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-interval", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=50)
    ap.add_argument("--log-interval", type=int, default=50)
    # io
    ap.add_argument("--data-path", required=True,
                    help="Path to a .jsonl file with text fields")
    ap.add_argument("--max-bytes", type=int, default=20_000_000,
                    help="Read up to this many characters from the JSONL")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()

    # device
    if a.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(a.device)
    print(f"device: {dev}")

    torch.manual_seed(a.seed)

    # run name
    tag = "elbalor" if a.use_elbalor else "baseline"
    run_name = a.run_name or f"{tag}-e{a.n_embd}-l{a.n_layer}-{a.steps}steps"
    run_dir = os.path.join(a.out_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    print(f"run: {run_dir}")

    # data
    if not os.path.exists(a.data_path):
        raise FileNotFoundError(a.data_path)
    print(f"loading {a.data_path} ...")
    text = load_jsonl(a.data_path, max_bytes=a.max_bytes)
    print(f"corpus: {len(text):,} chars")

    if len(text) < 1000:
        raise ValueError(
            f"corpus too small ({len(text)} chars). "
            f"Check the JSONL format."
        )

    print("\nsample (first 400 chars):")
    print(repr(text[:400]))
    print()

    ids, vocab_size, stoi, itos = build_vocab(text)
    print(f"vocab size: {vocab_size}")

    split = max(1, int(0.95 * len(ids)))
    train_ids = ids[:split]
    val_ids = ids[split:] if split < len(ids) else ids[:max(1, len(ids) // 20)]

    # model
    model = GPT(
        vocab_size=vocab_size,
        n_layer=a.n_layer,
        n_head=a.n_head,
        n_embd=a.n_embd,
        block_size=a.block_size,
        num_tasks=1,
        dropout=a.dropout,
        ffn_mult=a.ffn_mult,
        use_elbalor=a.use_elbalor,
        p_min=a.p_min,
    ).to(dev)

    print(f"params: {model.num_params():,}")

    opt = model.configure_optimizers(
        weight_decay=a.weight_decay,
        lr=a.lr,
        betas=(0.9, 0.95),
        device_type=dev.type,
    )

    # training loop
    model.train()
    t0 = time.time()
    best_val = float("inf")
    tokens_per_step = a.batch_size * a.grad_accum * a.block_size

    for step in range(a.steps):
        lr = get_lr(step, a.warmup, a.steps, a.lr, a.min_lr)
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        for micro in range(a.grad_accum):
            x, y = get_batch(train_ids, a.block_size, a.batch_size, dev)
            _, loss = model(x, y)
            loss = loss / a.grad_accum
            loss.backward()
            total_loss += loss.item()

        if a.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)

        opt.step()
        model.apply_therma_updates()

        if step % a.log_interval == 0:
            dt = time.time() - t0
            tok_per_sec = (step + 1) * tokens_per_step / max(dt, 1e-6)
            print(f"step {step:>6}  loss={total_loss:.4f}  "
                  f"lr={lr:.2e}  {tok_per_sec/1000:.1f}k tok/s", flush=True)

        if step > 0 and step % a.eval_interval == 0:
            train_loss = estimate_loss(
                model, train_ids, a.block_size, a.batch_size, dev,
                a.eval_batches,
            )
            val_loss = estimate_loss(
                model, val_ids, a.block_size, a.batch_size, dev,
                a.eval_batches,
            )
            print(f"  [eval @ {step}] train={train_loss:.4f}  "
                  f"val={val_loss:.4f}", flush=True)

            if val_loss < best_val:
                best_val = val_loss
                torch.save({
                    "step": step,
                    "model_state": model.state_dict(),
                    "opt_state": opt.state_dict(),
                    "val_loss": val_loss,
                    "config": vars(a),
                    "vocab_size": vocab_size,
                    "stoi": stoi,
                }, os.path.join(run_dir, "best.pt"))

    print("\nfinal eval...")
    train_loss = estimate_loss(
        model, train_ids, a.block_size, a.batch_size, dev, a.eval_batches,
    )
    val_loss = estimate_loss(
        model, val_ids, a.block_size, a.batch_size, dev, a.eval_batches,
    )
    print(f"  train={train_loss:.4f}  val={val_loss:.4f}")
    print(f"  best_val={best_val:.4f}")
    print(f"  total time: {time.time() - t0:.0f}s")

    torch.save({
        "step": a.steps,
        "model_state": model.state_dict(),
        "val_loss": val_loss,
        "config": vars(a),
        "vocab_size": vocab_size,
        "stoi": stoi,
    }, os.path.join(run_dir, "final.pt"))

    print("\nsample:")
    model.eval()
    context = torch.zeros((1, 1), dtype=torch.long, device=dev)
    out = model.generate(context, max_new_tokens=200, temperature=0.8, top_k=40)
    print("".join(itos[i] for i in out[0].tolist())[:500])


if __name__ == "__main__":
    main()