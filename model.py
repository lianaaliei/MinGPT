"""
model.py — A GPT-style decoder-only Transformer language model, assembled
from the gradient-checked layers in layers.py.

Architecture: token embedding + learned positional embedding -> N
transformer blocks (causal self-attention + feed-forward, pre-LN, residual
connections) -> final LayerNorm -> linear head -> softmax over vocabulary.
Trained with next-token prediction (cross-entropy) via backpropagation
through the entire stack, including through attention.
"""

import numpy as np
from layers import Param, Block, LayerNorm, Linear

rng = np.random.default_rng(1)


class GPT:
    def __init__(self, vocab_size, block_size, d_model=64, n_heads=4,
                 n_layers=3, d_hidden=None):
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.d_model = d_model
        d_hidden = d_hidden or d_model*4

        self.tok_emb = Param(rng.normal(0, 0.02, (vocab_size, d_model)))
        self.pos_emb = Param(rng.normal(0, 0.02, (block_size, d_model)))
        self.blocks = [Block(d_model, n_heads, d_hidden) for _ in range(n_layers)]
        self.ln_f = LayerNorm(d_model)
        self.head = Linear(d_model, vocab_size, bias=False)

        self._cache = {}

    def all_params(self):
        params = [self.tok_emb, self.pos_emb]
        for b in self.blocks:
            params += b.params()
        params += self.ln_f.params()
        params += self.head.params()
        return params

    def forward(self, idx):
        B, T = idx.shape
        assert T <= self.block_size
        tok = self.tok_emb.data[idx]
        pos = self.pos_emb.data[np.newaxis, :T, :]
        x = tok + pos
        self._cache['idx'] = idx
        self._cache['T'] = T
        for b in self.blocks:
            x = b.forward(x)
        x = self.ln_f.forward(x)
        logits = self.head.forward(x)
        return logits

    def backward(self, dlogits):
        dx = self.head.backward(dlogits)
        dx = self.ln_f.backward(dx)
        for b in reversed(self.blocks):
            dx = b.backward(dx)
        idx = self._cache['idx']
        T = self._cache['T']
        np.add.at(self.tok_emb.grad, idx, dx)
        self.pos_emb.grad[:T] += dx.sum(axis=0)

    def loss_and_backward(self, idx, targets):
        logits = self.forward(idx)
        B, T, V = logits.shape
        shifted = logits - logits.max(axis=-1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=-1, keepdims=True)

        flat_probs = probs.reshape(B*T, V)
        flat_targets = targets.reshape(B*T)
        correct_logprobs = -np.log(np.clip(flat_probs[np.arange(B*T), flat_targets], 1e-12, 1))
        loss = correct_logprobs.mean()

        dlogits = flat_probs.copy()
        dlogits[np.arange(B*T), flat_targets] -= 1
        dlogits /= (B*T)
        dlogits = dlogits.reshape(B, T, V)

        for p in self.all_params():
            p.zero_grad()
        self.backward(dlogits)
        return loss, probs

    def step(self, lr, t, wd=1e-4):
        for p in self.all_params():
            p.adam_step(lr, t, wd=wd)

    @staticmethod
    def softmax_np(x):
        x = x - x.max(axis=-1, keepdims=True)
        e = np.exp(x)
        return e/e.sum(axis=-1, keepdims=True)

    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits = self.forward(idx_cond)
            last = logits[:, -1, :] / temperature
            if top_k is not None:
                kth = np.sort(last, axis=-1)[:, -top_k]
                last = np.where(last < kth[:, None], -1e9, last)
            probs = self.softmax_np(last)
            next_id = np.array([[np.random.choice(self.vocab_size, p=probs[b])] for b in range(probs.shape[0])])
            idx = np.concatenate([idx, next_id], axis=1)
        return idx
