"""
layers.py — The building blocks of a Transformer, implemented from scratch.

Every layer here has a hand-derived forward pass AND backward pass (no
autograd, no PyTorch). This includes the hardest one: causal multi-head
self-attention, whose backward pass requires differentiating through a
softmax that sits between two matrix multiplications. Every layer is
verified against numerical gradients in test_gradients.py before anything
is trained on top of it — this file should not be trusted by inspection,
it's trusted because the gradient checks pass.
"""

import numpy as np

rng = np.random.default_rng(0)


# ---------------------------------------------------------------------------
# Base parameter container: gives every layer Adam-optimizer bookkeeping
# ---------------------------------------------------------------------------
class Param:
    def __init__(self, array):
        self.data = array
        self.grad = np.zeros_like(array)
        self.m = np.zeros_like(array)
        self.v = np.zeros_like(array)

    def adam_step(self, lr, t, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.0):
        g = self.grad + wd * self.data
        self.m[:] = beta1*self.m + (1-beta1)*g
        self.v[:] = beta2*self.v + (1-beta2)*(g*g)
        mhat = self.m/(1-beta1**t)
        vhat = self.v/(1-beta2**t)
        self.data -= lr * mhat/(np.sqrt(vhat)+eps)

    def zero_grad(self):
        self.grad[:] = 0


# ---------------------------------------------------------------------------
# Linear layer
# ---------------------------------------------------------------------------
class Linear:
    def __init__(self, n_in, n_out, bias=True):
        scale = 1.0/np.sqrt(n_in)
        self.W = Param(rng.uniform(-scale, scale, (n_in, n_out)))
        self.b = Param(np.zeros(n_out)) if bias else None
        self.x = None

    def forward(self, x):
        self.x = x
        y = x @ self.W.data
        if self.b is not None:
            y = y + self.b.data
        return y

    def backward(self, dy):
        x = self.x
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        dy2 = dy.reshape(-1, dy.shape[-1])
        self.W.grad += x2.T @ dy2
        if self.b is not None:
            self.b.grad += dy2.sum(axis=0)
        dx = dy2 @ self.W.data.T
        return dx.reshape(orig_shape)

    def params(self):
        return [self.W] + ([self.b] if self.b is not None else [])


# ---------------------------------------------------------------------------
# LayerNorm
# ---------------------------------------------------------------------------
class LayerNorm:
    def __init__(self, dim, eps=1e-5):
        self.gamma = Param(np.ones(dim))
        self.beta = Param(np.zeros(dim))
        self.eps = eps
        self.cache = None

    def forward(self, x):
        mu = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        std_inv = 1.0/np.sqrt(var+self.eps)
        xhat = (x-mu)*std_inv
        y = self.gamma.data*xhat + self.beta.data
        self.cache = (xhat, std_inv)
        return y

    def backward(self, dy):
        xhat, std_inv = self.cache
        D = dy.shape[-1]
        self.gamma.grad += (dy*xhat).reshape(-1, D).sum(axis=0)
        self.beta.grad += dy.reshape(-1, D).sum(axis=0)

        dxhat = dy * self.gamma.data
        dx = (1.0/D) * std_inv * (
            D*dxhat
            - dxhat.sum(axis=-1, keepdims=True)
            - xhat * (dxhat*xhat).sum(axis=-1, keepdims=True)
        )
        return dx

    def params(self):
        return [self.gamma, self.beta]


# ---------------------------------------------------------------------------
# ReLU
# ---------------------------------------------------------------------------
class ReLU:
    def forward(self, x):
        self.mask = x > 0
        return x*self.mask
    def backward(self, dy):
        return dy*self.mask
    def params(self):
        return []


# ---------------------------------------------------------------------------
# Causal multi-head self-attention
# ---------------------------------------------------------------------------
class CausalSelfAttention:
    def __init__(self, d_model, n_heads):
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.Wq = Linear(d_model, d_model)
        self.Wk = Linear(d_model, d_model)
        self.Wv = Linear(d_model, d_model)
        self.Wo = Linear(d_model, d_model)
        self.cache = None

    def _split_heads(self, x):
        B, T, D = x.shape
        x = x.reshape(B, T, self.n_heads, self.d_head)
        return x.transpose(0, 2, 1, 3)  # (B, H, T, d_head)

    def _merge_heads(self, x):
        B, H, T, d = x.shape
        return x.transpose(0, 2, 1, 3).reshape(B, T, H*d)

    def forward(self, x):
        B, T, D = x.shape
        Q = self._split_heads(self.Wq.forward(x))
        K = self._split_heads(self.Wk.forward(x))
        V = self._split_heads(self.Wv.forward(x))

        scale = 1.0/np.sqrt(self.d_head)
        scores = Q @ K.transpose(0, 1, 3, 2) * scale  # (B,H,T,T)
        causal_mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = np.where(causal_mask, -1e9, scores)

        scores_max = scores.max(axis=-1, keepdims=True)
        exp = np.exp(scores - scores_max)
        exp = np.where(causal_mask, 0.0, exp)
        A = exp / exp.sum(axis=-1, keepdims=True)

        out = A @ V  # (B,H,T,d_head)
        merged = self._merge_heads(out)
        y = self.Wo.forward(merged)

        self.cache = (Q, K, V, A, causal_mask, scale)
        return y

    def backward(self, dy):
        Q, K, V, A, causal_mask, scale = self.cache
        dmerged = self.Wo.backward(dy)
        B, T, D = dmerged.shape
        dout = self._split_heads(dmerged)  # (B,H,T,d_head)

        dA = dout @ V.transpose(0, 1, 3, 2)     # (B,H,T,T)
        dV = A.transpose(0, 1, 3, 2) @ dout     # (B,H,T,d_head)

        dscores = A * (dA - (dA*A).sum(axis=-1, keepdims=True))
        dscores = np.where(causal_mask, 0.0, dscores)

        dQ = (dscores @ K) * scale
        dK = (dscores.transpose(0, 1, 3, 2) @ Q) * scale

        dQ_merged = self._merge_heads(dQ)
        dK_merged = self._merge_heads(dK)
        dV_merged = self._merge_heads(dV)

        dx_q = self.Wq.backward(dQ_merged)
        dx_k = self.Wk.backward(dK_merged)
        dx_v = self.Wv.backward(dV_merged)
        return dx_q + dx_k + dx_v

    def params(self):
        return self.Wq.params()+self.Wk.params()+self.Wv.params()+self.Wo.params()


# ---------------------------------------------------------------------------
# Feed-forward MLP block
# ---------------------------------------------------------------------------
class FeedForward:
    def __init__(self, d_model, d_hidden):
        self.fc1 = Linear(d_model, d_hidden)
        self.act = ReLU()
        self.fc2 = Linear(d_hidden, d_model)

    def forward(self, x):
        h = self.act.forward(self.fc1.forward(x))
        return self.fc2.forward(h)

    def backward(self, dy):
        dh = self.fc2.backward(dy)
        dh = self.act.backward(dh)
        return self.fc1.backward(dh)

    def params(self):
        return self.fc1.params() + self.fc2.params()


# ---------------------------------------------------------------------------
# Transformer block: LN -> Attn -> residual -> LN -> FFN -> residual
# ---------------------------------------------------------------------------
class Block:
    def __init__(self, d_model, n_heads, d_hidden):
        self.ln1 = LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.ln2 = LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_hidden)

    def forward(self, x):
        a = self.attn.forward(self.ln1.forward(x))
        x = x + a
        f = self.ffn.forward(self.ln2.forward(x))
        x = x + f
        return x

    def backward(self, dy):
        df = dy
        dx_mid_from_ffn = self.ln2.backward(self.ffn.backward(df))
        dx_mid = dy + dx_mid_from_ffn
        da = dx_mid
        dx_in_from_attn = self.ln1.backward(self.attn.backward(da))
        dx_in = dx_mid + dx_in_from_attn
        return dx_in

    def params(self):
        return self.ln1.params()+self.attn.params()+self.ln2.params()+self.ffn.params()
