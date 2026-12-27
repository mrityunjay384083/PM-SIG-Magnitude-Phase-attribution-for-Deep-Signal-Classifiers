"""DFT-LRP: layer-wise relevance propagation (LRP) to frequency bins through a virtual DFT
inspection layer (Vielhaben et al., Pattern Recognit. 2024).

Network rules (Montavon et al., 2019): LRP-0 at the output layer and global average pooling,
LRP-epsilon with epsilon = EPS_SCALE * std(z) at every convolutional layer (including the input
layer, whose inputs are signed). Batch normalization (inference mode) is folded into the
preceding convolution. The input layer gives R(x_n) = x_n c_n. The virtual layer represents
x = M_re a + M_im b with a = Re X, b = Im X of the one-sided DFT; LRP-0 on this bias-free
linear layer gives R(a_k) = a_k (M_re^T c)_k and R(b_k) = b_k (M_im^T c)_k, and the relevance of
bin k is R(a_k) + R(b_k). Relevance is conserved through the virtual layer.
"""
import jax, jax.numpy as jnp, numpy as np

EPS_SCALE = 0.25


def _sign0(z):
    return jnp.where(z >= 0, 1.0, -1.0)


def fcn_layers(params, state):
    """Folded convolutions [(W, b)] and dense (W, b) of model_fcn."""
    convs = []
    for p, s in zip(params[:-1], state):
        scale = p["g"] / jnp.sqrt(s["var"] + 1e-5)
        convs.append((p["W"] * scale[:, None, None], (p["b"] - s["mu"]) * scale + p["be"]))
    return convs, (params[-1]["W"], params[-1]["b"])


def circ_layers(params):
    convs = [(W, b) for W, b in params[:-1]]
    return convs, params[-1]


def conv_same(h, W):
    return jax.lax.conv_general_dilated(h[None], W, (1,), "SAME", dimension_numbers=("NCH", "OIH", "NCH"))[0]


def conv_circ(h, W):
    p = W.shape[-1] // 2
    hp = jnp.concatenate([h[:, -p:], h, h[:, :p]], axis=1)
    return jax.lax.conv_general_dilated(hp[None], W, (1,), "VALID", dimension_numbers=("NCH", "OIH", "NCH"))[0]


def lrp_time(convs, dense, conv_fn, x, c, eps_scale=EPS_SCALE):
    """Returns (R_x, c_in, z_c): time-domain relevance, input backward signal, explained logit."""
    a = [x[None, :]]; zs = []
    h = x[None, :]
    for W, b in convs:
        z = conv_fn(h, W) + b[:, None]
        zs.append(z); h = jax.nn.relu(z); a.append(h)
    N = h.shape[1]
    g = h.mean(axis=1)
    Wd, bd = dense
    zc = g @ Wd[:, c] + bd[c]
    # LRP-0 at the dense layer, starting from R = z_c
    R_g = g * Wd[:, c] * zc / (zc + 1e-9 * _sign0(zc))
    # LRP-0 through global average pooling
    R = (h / N) * (R_g / (g + 1e-9 * _sign0(g)))[:, None]
    c_in = None
    for l in range(len(convs) - 1, -1, -1):
        W, _ = convs[l]
        z = zs[l]
        eps = eps_scale * jnp.std(z)
        s = R / (z + eps * _sign0(z))
        _, vjp = jax.vjp(lambda inp: conv_fn(inp, W), a[l])
        cvec = vjp(s)[0]
        R = a[l] * cvec
        if l == 0:
            c_in = cvec[0]
    return R[0], c_in, zc


def dft_basis(n):
    K = n // 2 + 1
    I = jnp.eye(K, dtype=jnp.complex64)
    M_re = jnp.fft.irfft(I, n=n, axis=1).T          # (n, K)
    M_im = jnp.fft.irfft(1j * I, n=n, axis=1).T
    return M_re, M_im


def dft_lrp(convs, dense, conv_fn, x, c, M_re, M_im, eps_scale=EPS_SCALE):
    """Relevance of each one-sided DFT bin (signed), plus time-domain relevance."""
    R_x, c_in, zc = lrp_time(convs, dense, conv_fn, x, c, eps_scale)
    X = jnp.fft.rfft(x)
    R_bins = jnp.real(X) * (M_re.T @ c_in) + jnp.imag(X) * (M_im.T @ c_in)
    return R_bins, R_x, zc
