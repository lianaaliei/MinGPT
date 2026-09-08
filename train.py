"""
train.py — Train the from-scratch GPT on the synthetic corpus, tracking
loss and sampling generated text at increasing checkpoints so you can
watch it go from random noise to structured (if simple) sentences.
"""
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import GPT
from corpus import generate_corpus

np.random.seed(0)


def build_dataset(text, block_size):
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    data = np.array([stoi[c] for c in text], dtype=np.int64)
    return data, stoi, itos


def get_batch(data, block_size, batch_size, rng):
    ix = rng.integers(0, len(data)-block_size-1, batch_size)
    X = np.stack([data[i:i+block_size] for i in ix])
    Y = np.stack([data[i+1:i+block_size+1] for i in ix])
    return X, Y


def decode(itos, ids):
    return "".join(itos[i] for i in ids)


def sample_text(model, stoi, itos, prompt, n=200, temperature=0.8, top_k=8):
    idx = np.array([[stoi.get(c, 0) for c in prompt]])
    out = model.generate(idx, n, temperature=temperature, top_k=top_k)
    return decode(itos, out[0].tolist())


def main():
    print("Generating synthetic training corpus...")
    text = generate_corpus(n_sentences=1800, seed=0)
    block_size = 48
    data, stoi, itos = build_dataset(text, block_size)
    vocab_size = len(stoi)
    print(f"Corpus length: {len(text)} chars, vocab size: {vocab_size}")
    print(f"Vocabulary: {''.join(sorted(stoi.keys()))!r}")

    split = int(len(data)*0.9)
    train_data, val_data = data[:split], data[split:]

    model = GPT(vocab_size=vocab_size, block_size=block_size,
                d_model=64, n_heads=4, n_layers=3, d_hidden=160)
    n_params = sum(p.data.size for p in model.all_params())
    print(f"Model: d_model=64, 4 heads, 3 layers -> {n_params:,} parameters")

    rng = np.random.default_rng(0)
    batch_size = 32
    n_steps = 2500
    lr_max = 3e-3
    warmup = 100

    history = {"step": [], "train_loss": [], "val_loss": []}
    checkpoints_text = []

    t0 = time.time()
    for step in range(1, n_steps+1):
        lr = lr_max * min(1.0, step/warmup)
        X, Y = get_batch(train_data, block_size, batch_size, rng)
        loss, _ = model.loss_and_backward(X, Y)
        model.step(lr, step)

        if step % 100 == 0 or step == 1:
            Xv, Yv = get_batch(val_data, block_size, min(batch_size, len(val_data)-block_size-1), rng)
            vlogits = model.forward(Xv)
            vshift = vlogits - vlogits.max(axis=-1, keepdims=True)
            vexp = np.exp(vshift)
            vprobs = vexp/vexp.sum(axis=-1, keepdims=True)
            vp = vprobs.reshape(-1, vocab_size)
            vt = Yv.reshape(-1)
            val_loss = -np.log(np.clip(vp[np.arange(len(vt)), vt], 1e-12, 1)).mean()

            history["step"].append(step)
            history["train_loss"].append(loss)
            history["val_loss"].append(val_loss)
            elapsed = time.time()-t0
            print(f"  step {step:5d}/{n_steps}  train_loss {loss:.3f}  val_loss {val_loss:.3f}  "
                  f"({elapsed:.1f}s elapsed, {step/elapsed:.1f} steps/s)")

        if step in (1, 200, 600, 1200, 2500):
            sample = sample_text(model, stoi, itos, prompt="The ", n=150, temperature=0.7, top_k=6)
            checkpoints_text.append((step, sample))

    total_time = time.time()-t0
    print(f"\nTraining complete in {total_time:.1f}s ({n_steps/total_time:.1f} steps/s)")

    print("\n" + "="*70)
    print("GENERATED TEXT AT INCREASING TRAINING CHECKPOINTS")
    print("="*70)
    for step, sample in checkpoints_text:
        print(f"\n--- step {step} ---")
        print(sample)

    fig, ax = plt.subplots(figsize=(9,5))
    fig.patch.set_facecolor('#0B0F19'); ax.set_facecolor('#131a2b')
    ax.plot(history["step"], history["train_loss"], color="#22D3EE", label="train loss")
    ax.plot(history["step"], history["val_loss"], color="#FACC15", label="val loss")
    ax.axhline(y=np.log(vocab_size), color="#F87171", linestyle="--", linewidth=1,
               label=f"random guessing (ln({vocab_size})={np.log(vocab_size):.2f})")
    ax.set_xlabel("Training step", color="white")
    ax.set_ylabel("Cross-entropy loss (nats)", color="white")
    ax.set_title("From-Scratch GPT — Training Loss", color="white", fontsize=14)
    ax.tick_params(colors="white")
    for s in ax.spines.values(): s.set_color("#333a4d")
    ax.legend(facecolor="#131a2b", labelcolor="white")
    fig.tight_layout()
    fig.savefig("training_loss.png", dpi=130, facecolor="#0B0F19")
    print("\nSaved training_loss.png")

    print("\n" + "="*70)
    print("FINAL MODEL — SAMPLES FROM DIFFERENT PROMPTS")
    print("="*70)
    for prompt in ["The dragon ", "Then, the ", "The wizard "]:
        sample = sample_text(model, stoi, itos, prompt=prompt, n=180, temperature=0.7, top_k=6)
        print(f"\nPrompt: {prompt!r}")
        print(sample)

    with open("checkpoints_and_samples.txt", "w") as f:
        f.write("GENERATED TEXT AT INCREASING TRAINING CHECKPOINTS\n" + "="*70 + "\n")
        for step, sample in checkpoints_text:
            f.write(f"\n--- step {step} ---\n{sample}\n")
    print("\nSaved checkpoints_and_samples.txt")


if __name__ == "__main__":
    main()
