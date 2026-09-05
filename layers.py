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
