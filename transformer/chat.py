"""
Chat with nanoJervis — the char-level Elbàlor transformer.

Loads best.pt, runs an interactive loop. Each turn gets formatted
as <|user|>...<|end|><|assistant|> and the model completes it.
Stops at <|end|> or after max_new_tokens.

Commands:
    /reset    clear conversation context
    /quit     exit
"""

import sys
import torch
from gpt import GPT


CKPT_PATH = "runs/elbalor-e384-l6-5000steps/best.pt"
BLOCK_SIZE = 256
MAX_NEW = 200
TEMPERATURE = 0.7
TOP_K = 40


def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model = GPT(
        vocab_size=ckpt["vocab_size"],
        n_layer=6, n_head=6, n_embd=384,
        block_size=BLOCK_SIZE,
        use_elbalor=True, p_min=1.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    stoi = ckpt["stoi"]
    itos = {i: c for c, i in stoi.items()}
    print(f"loaded {CKPT_PATH}")
    print(f"val_loss: {ckpt['val_loss']:.4f}")
    print()
    return model, stoi, itos, device


def encode(text, stoi, device):
    ids = [stoi[c] for c in text if c in stoi]
    return torch.tensor([ids], dtype=torch.long, device=device)


def decode(token_ids, itos):
    return "".join(itos[i] for i in token_ids if i in itos)


@torch.no_grad()
def generate_reply(model, context, stoi, itos, device):
    """Generate assistant reply, stop at <|end|>."""
    ids = encode(context, stoi, device)

    # Truncate to block_size from the left
    if ids.shape[1] > BLOCK_SIZE:
        ids = ids[:, -BLOCK_SIZE:]

    generated = []
    stop_str = "<|end|>"

    for _ in range(MAX_NEW):
        idx_cond = ids[:, -BLOCK_SIZE:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / TEMPERATURE

        if TOP_K is not None:
            v, _ = torch.topk(logits, TOP_K)
            logits[logits < v[:, [-1]]] = float("-inf")

        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, 1)
        ids = torch.cat([ids, next_id], dim=1)

        generated.append(next_id.item())

        # Check for stop token
        tail = decode(generated[-len(stop_str):], itos)
        if tail == stop_str:
            break

    reply = decode(generated, itos)
    # Strip trailing <|end|> and anything after
    if stop_str in reply:
        reply = reply.split(stop_str)[0]
    return reply


def main():
    model, stoi, itos, device = load_model()

    print("=" * 60)
    print("  nanoJervis — type /quit to exit, /reset to clear context")
    print("=" * 60)
    print()

    context = ""

    while True:
        try:
            user_input = input("you: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            break

        if not user_input:
            continue

        if user_input == "/quit":
            print("bye")
            break

        if user_input == "/reset":
            context = ""
            print("[context cleared]\n")
            continue

        # Append user turn
        context += f"<|user|>{user_input}<|end|><|assistant|>"

        reply = generate_reply(model, context, stoi, itos, device)
        print(f"jervis: {reply}\n")

        # Append assistant reply to context
        context += reply + "<|end|>"


if __name__ == "__main__":
    main()