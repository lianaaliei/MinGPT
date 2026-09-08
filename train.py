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
