"""
test_gradients.py — Numerical gradient checking.

This is THE standard way to verify a from-scratch backward pass is
mathematically correct, especially for something as easy to get subtly
wrong as attention backprop. For every layer: compute the analytic
gradient via backward(), then independently estimate the same gradient
via central finite differences (nudge one parameter up and down by a tiny
epsilon, see how the loss moves), and require them to match closely. If
attention's backward pass had a sign error or a wrong axis anywhere, this
test would fail immediately and unambiguously — there is no way to fake
passing a gradient check.
"""
import numpy as np
from layers import Linear, LayerNorm, ReLU, CausalSelfAttention, FeedForward, Block

rng = np.random.default_rng(42)


def rel_error(a, b, floor=1e-6):
    """Relative error with an absolute floor — when both the analytic and
    numeric gradient are near machine epsilon (which genuinely happens,
    e.g. attention's K-bias gradient vanishes because softmax is shift-
    invariant), plain relative error is numerically meaningless noise,
    not a bug signal."""
    return abs(a-b) / max(abs(a), abs(b), floor)


def check_layer(name, layer, x, n_samples=25):
    """Random upstream gradient dy, verify dL/dx and every parameter's
    dL/dparam against numerical estimates, where L = sum(out * dy_fixed)
    for a fixed random dy_fixed (the 'directional derivative' trick —
    validates the full Jacobian-vector product backward() computes)."""
    out = layer.forward(x)
    dy = rng.normal(0, 1, out.shape)

    def loss_x(xv):
        return np.sum(layer.forward(xv) * dy)

    layer.forward(x)
    for p in layer.params():
        p.zero_grad()
    dx_analytic = layer.backward(dy)

    flat_idx = list(np.ndindex(x.shape))
    if len(flat_idx) > n_samples:
        sample_idx = [flat_idx[i] for i in rng.choice(len(flat_idx), n_samples, replace=False)]
    else:
        sample_idx = flat_idx
    max_err = 0.0
    for idx in sample_idx:
        orig = x[idx]
        eps = 1e-5
        x[idx] = orig+eps; fplus = loss_x(x)
        x[idx] = orig-eps; fminus = loss_x(x)
        x[idx] = orig
        num = (fplus-fminus)/(2*eps)
        ana = dx_analytic[idx]
        err = rel_error(num, ana)
        max_err = max(max_err, err)
    assert max_err < 1e-3, f"{name}: dL/dx rel error {max_err:.2e} too large"

    for p_i, p in enumerate(layer.params()):
        def loss_p():
            return np.sum(layer.forward(x) * dy)
        flat = list(np.ndindex(p.data.shape))
        sample = [flat[i] for i in rng.choice(len(flat), min(n_samples, len(flat)), replace=False)]
        max_perr = 0.0
        for idx in sample:
            orig = p.data[idx]
            eps = 1e-5
            p.data[idx] = orig+eps; fplus = loss_p()
            p.data[idx] = orig-eps; fminus = loss_p()
            p.data[idx] = orig
            num = (fplus-fminus)/(2*eps)
            ana = p.grad[idx]
            err = rel_error(num, ana)
            max_perr = max(max_perr, err)
        assert max_perr < 1e-3, f"{name}: param[{p_i}] grad rel error {max_perr:.2e} too large"

    print(f"  [PASS] {name}: dL/dx max_rel_err={max_err:.2e}, all params within tolerance")


def test_linear():
    x = rng.normal(0, 1, (3, 5, 7))
    layer = Linear(7, 4)
    check_layer("Linear", layer, x)

def test_layernorm():
    x = rng.normal(0, 1, (3, 5, 8))
    layer = LayerNorm(8)
    check_layer("LayerNorm", layer, x)
