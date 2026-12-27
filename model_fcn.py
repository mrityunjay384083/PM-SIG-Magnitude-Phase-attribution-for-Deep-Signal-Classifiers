"""Fully convolutional network (FCN) for time-series classification, following
Wang, Yan & Oates (IJCNN 2017): three conv blocks (128-256-128 filters, kernels 8-5-3),
batch normalisation, ReLU, global average pooling, softmax. Zero ('SAME') padding, i.e. the
standard, NOT circularly shift-invariant, configuration. Plain JAX; AdamW via optax.
`width` scales the filter counts (1.0 = original FCN)."""
import jax, jax.numpy as jnp, numpy as np, optax

KS = (8, 5, 3)


def init(key, n_classes, width=1.0):
    ch = [int(round(c * width)) for c in (128, 256, 128)]
    params, state, cin = [], [], 1
    for c, k in zip(ch, KS):
        key, k1 = jax.random.split(key)
        W = jax.random.normal(k1, (c, cin, k)) * np.sqrt(2.0 / (cin * k))
        params.append(dict(W=W, b=jnp.zeros(c), g=jnp.ones(c), be=jnp.zeros(c)))
        state.append(dict(mu=jnp.zeros(c), var=jnp.ones(c)))
        cin = c
    key, k1 = jax.random.split(key)
    params.append(dict(W=jax.random.normal(k1, (cin, n_classes)) * np.sqrt(1.0 / cin),
                       b=jnp.zeros(n_classes)))
    return params, state


def _conv(h, W, b):
    y = jax.lax.conv_general_dilated(h, W, (1,), "SAME", dimension_numbers=("NCH", "OIH", "NCH"))
    return y + b[None, :, None]


def forward_batch(params, state, X, train):
    """X: (B,N). Returns logits (B,C) and new BN state."""
    h = X[:, None, :]
    new_state = []
    for p, s in zip(params[:-1], state):
        h = _conv(h, p["W"], p["b"])
        if train:
            mu = h.mean(axis=(0, 2)); var = h.var(axis=(0, 2))
            new_state.append(dict(mu=0.9 * s["mu"] + 0.1 * mu, var=0.9 * s["var"] + 0.1 * var))
        else:
            mu, var = s["mu"], s["var"]; new_state.append(s)
        h = (h - mu[None, :, None]) / jnp.sqrt(var[None, :, None] + 1e-5)
        h = jax.nn.relu(h * p["g"][None, :, None] + p["be"][None, :, None])
    h = h.mean(axis=2)
    return h @ params[-1]["W"] + params[-1]["b"], new_state


def make_logits(params, state):
    """Single-input inference function x:(N,) -> logits (C,), BN in eval mode."""
    def f(x):
        return forward_batch(params, state, x[None, :], False)[0][0]
    return f


def train(key, X, y, n_classes, epochs=100, bs=32, lr=1e-3, wd=1e-4, width=1.0, verbose=False,
          class_weight=None):
    params, state = init(key, n_classes, width)
    sched = optax.cosine_decay_schedule(lr, epochs * int(np.ceil(len(X) / bs)))
    opt = optax.adamw(sched, weight_decay=wd)
    ost = opt.init(params)
    cw = jnp.ones(n_classes) if class_weight is None else jnp.asarray(class_weight)

    def loss(p, s, xb, yb):
        lg, ns = forward_batch(p, s, xb, True)
        l = optax.softmax_cross_entropy_with_integer_labels(lg, yb)
        w = cw[yb]
        return (l * w).sum() / w.sum(), ns

    @jax.jit
    def step(p, s, o, xb, yb):
        (l, ns), gr = jax.value_and_grad(loss, has_aux=True)(p, s, xb, yb)
        up, o = opt.update(gr, o, p)
        return optax.apply_updates(p, up), ns, o, l

    rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2**30)))
    Xj, yj = jnp.asarray(X, jnp.float32), jnp.asarray(y)
    n = len(X)
    for ep in range(epochs):
        idx = rng.permutation(n)
        for i in range(0, n - bs + 1 if n >= bs else 1, bs):
            j = idx[i:i + bs]
            params, state, ost, l = step(params, state, ost, Xj[j], yj[j])
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            print(ep, float(l), flush=True)
    return params, state


def predict(params, state, X, bs=256):
    out = []
    fb = jax.jit(lambda xb: forward_batch(params, state, xb, False)[0])
    for i in range(0, len(X), bs):
        out.append(np.asarray(fb(jnp.asarray(X[i:i + bs], jnp.float32))))
    return np.concatenate(out)


def accuracy(params, state, X, y):
    return float((predict(params, state, X).argmax(1) == np.asarray(y)).mean())
