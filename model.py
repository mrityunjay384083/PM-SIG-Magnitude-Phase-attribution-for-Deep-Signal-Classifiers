"""Small 1-D CNN with circular padding and global average pooling (exactly circular-shift
invariant), implemented in plain JAX; trained with Adam (optax)."""
import jax
import jax.numpy as jnp
import numpy as np
import optax

CH = (32, 32, 32)
KS = 7


def init(key, n_classes, ch=CH, ks=KS):
    params = []
    cin = 1
    for c in ch:
        key, k1 = jax.random.split(key)
        W = jax.random.normal(k1, (c, cin, ks)) * np.sqrt(2.0 / (cin * ks))
        params.append((W, jnp.zeros((c,))))
        cin = c
    key, k1 = jax.random.split(key)
    Wd = jax.random.normal(k1, (cin, n_classes)) * np.sqrt(1.0 / cin)
    params.append((Wd, jnp.zeros((n_classes,))))
    return params


def _conv_circ(h, W, b):
    # h: (C,N); circular padding
    p = W.shape[-1] // 2
    hp = jnp.concatenate([h[:, -p:], h, h[:, :p]], axis=1)
    y = jax.lax.conv_general_dilated(hp[None], W, (1,), "VALID",
                                     dimension_numbers=("NCH", "OIH", "NCH"))[0]
    return y + b[:, None]


def logits(params, x):
    """x: (N,) -> (n_classes,)"""
    h = x[None, :]
    for W, b in params[:-1]:
        h = jax.nn.relu(_conv_circ(h, W, b))
    h = h.mean(axis=1)
    Wd, bd = params[-1]
    return h @ Wd + bd


batched = jax.vmap(logits, in_axes=(None, 0))


def train(key, X, y, n_classes, epochs=300, bs=64, lr=1e-3, wd=1e-4, verbose=False):
    params = init(key, n_classes)
    opt = optax.adamw(lr, weight_decay=wd)
    st = opt.init(params)

    def loss(p, xb, yb):
        lg = batched(p, xb)
        return optax.softmax_cross_entropy_with_integer_labels(lg, yb).mean()

    @jax.jit
    def step(p, s, xb, yb):
        l, gr = jax.value_and_grad(loss)(p, xb, yb)
        up, s = opt.update(gr, s, p)
        return optax.apply_updates(p, up), s, l

    rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2**30)))
    Xj, yj = jnp.asarray(X, params[0][0].dtype), jnp.asarray(y)
    n = len(X)
    for ep in range(epochs):
        idx = rng.permutation(n)
        for i in range(0, n, bs):
            j = idx[i:i + bs]
            params, st, l = step(params, st, Xj[j], yj[j])
        if verbose and (ep % 50 == 0 or ep == epochs - 1):
            print(ep, float(l))
    return params


def accuracy(params, X, y):
    pr = np.asarray(jnp.argmax(batched(params, jnp.asarray(X, params[0][0].dtype)), -1))
    return float((pr == np.asarray(y)).mean())
