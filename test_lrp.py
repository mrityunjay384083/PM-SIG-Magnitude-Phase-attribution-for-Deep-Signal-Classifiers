import pickle, jax, jax.numpy as jnp, numpy as np
import model_fcn as F, model as Mc
from lrp import *
# 1) LRP-0 equals gradient x input for a bias-free ReLU network (FCN, folded BN, biases zeroed)
ck = pickle.load(open("results2/model_GunPoint_s0.pkl", "rb"))
convs, dense = fcn_layers(ck["params"], ck["state"])
convs0 = [(W, jnp.zeros_like(b)) for W, b in convs]; dense0 = (dense[0], jnp.zeros_like(dense[1]))
x = jnp.asarray(np.random.default_rng(0).normal(size=150).astype(np.float32))
def f0(x, c):
    h = x[None]
    for W, b in convs0: h = jax.nn.relu(conv_same(h, W) + b[:, None])
    return (h.mean(1) @ dense0[0] + dense0[1])[c]
R0, cin0, zc0 = lrp_time(convs0, dense0, conv_same, x, 1, eps_scale=0.0)
gxi = x * jax.grad(f0)(x, 1)
print("LRP-0 vs gradient*input (bias-free): max abs diff", float(jnp.max(jnp.abs(R0 - gxi))), " sum R", float(R0.sum()), " logit", float(zc0))
# 2) the folded network reproduces the trained FCN logits
lg = F.make_logits(ck["params"], ck["state"])
def ff(x, c):
    h = x[None]
    for W, b in convs: h = jax.nn.relu(conv_same(h, W) + b[:, None])
    return (h.mean(1) @ dense[0] + dense[1])[c]
print("folded vs original logit:", float(ff(x, 0)), float(lg(x)[0]))
# 3) conservation through the virtual DFT layer
M_re, M_im = dft_basis(150)
Rb, Rx, zc = dft_lrp(convs, dense, conv_same, x, 0, M_re, M_im)
print("sum bins", float(Rb.sum()), " sum time", float(Rx.sum()), " logit", float(zc))
# 4) shift invariance of DFT-LRP for a circular network (synthetic-task model)
ckc = pickle.load(open("results2/model_synthP_s0.pkl", "rb"))
cc, dc = circ_layers(ckc["params"])
M_re2, M_im2 = dft_basis(256)
xs = jnp.asarray(np.random.default_rng(1).normal(size=256).astype(np.float32))
r1 = dft_lrp(cc, dc, conv_circ, xs, 1, M_re2, M_im2)[0]
r2 = dft_lrp(cc, dc, conv_circ, jnp.roll(xs, 37), 1, M_re2, M_im2)[0]
print("circular net, shift 37: rel diff of bin relevances", float(jnp.linalg.norm(r1 - r2) / jnp.linalg.norm(r1)))
print("circular logit check:", float(Mc.logits(ckc["params"], xs)[1]), float(dft_lrp(cc, dc, conv_circ, xs, 1, M_re2, M_im2)[2]))
