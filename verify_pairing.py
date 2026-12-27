"""Analytic checks of the Syn-X2 comparison (small toy functions with known answers).
1. Bilinear g = sum_kl M_kl a_k p_l: J equals delta_k M_kl Delta_l exactly; the Integrated
   Hessians block (both halves) equals one half of it, so its total is I/2.
2. Additive across pairs, g = h1(a_A, p_C) + h2(a_B, p_D): the cross-pair blocks of J and of
   Integrated Hessians are zero (pairing score 1); the product of the marginal maps is not.
Writes results2/verify_pairing.json."""
import json
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
from interaction import CrossHessian
from pmsig2 import wrap

K = 16
rng = np.random.default_rng(0)
A_ref = jnp.asarray(rng.uniform(0.5, 1.5, K)); A = jnp.asarray(rng.uniform(0.5, 1.5, K))
Phi = jnp.asarray(rng.uniform(-np.pi, np.pi, K)); Pb = Phi - jnp.asarray(rng.uniform(-np.pi, np.pi, K))  # no wrapping: toys are not periodic
dA, dphi = A - A_ref, wrap(Phi - Pb)
gx, gw = np.polynomial.legendre.leggauss(64); u = (gx + 1) / 2; wu = gw / 2 * (-u * np.log(u))


def ih(CH, c=0):
    G = sum(wq * CH.H(A_ref + uq * dA, Pb + uq * dphi, c) for uq, wq in zip(u, wu))
    return 2.0 * np.asarray(dA[:, None] * G * dphi[None, :])


res = {"sum_weights_ih": float(wu.sum())}
Mm = jnp.asarray(rng.normal(size=(K, K)))
CH = CrossHessian(lambda a, p, c: a @ Mm @ p)
J, I, _ = CH.matrix(A, A_ref, Phi, Pb[None], 0, S=8)
Jtrue = np.asarray(dA[:, None] * Mm * dphi[None, :])
res["bilinear_J_maxerr"] = float(np.abs(J - Jtrue).max() / np.abs(Jtrue).max())
res["bilinear_sumJ_over_I"] = float(J.sum() / I[0])
res["bilinear_sumIH_over_I"] = float(ih(CH).sum() / I[0])

Ab, Bb, Cb, Db = np.arange(0, 4), np.arange(4, 8), np.arange(8, 12), np.arange(12, 16)
w = jnp.asarray(rng.normal(size=K)); v = jnp.asarray(rng.normal(size=K))
h = lambda a, p, R, Q: jnp.tanh(a[R] @ w[R]) * jnp.sin(p[Q] @ v[Q]) + jnp.tanh(a[R] @ w[R]) ** 2 * jnp.cos(p[Q] @ v[Q])
CH2 = CrossHessian(lambda a, p, c: h(a, p, Ab, Cb) + h(a, p, Bb, Db))
J2, I2, _ = CH2.matrix(A, A_ref, Phi, Pb[None], 0, S=16)
IH2 = ih(CH2)


def T(X):
    b = lambda R, Q: np.abs(X[np.ix_(R, Q)]).sum()
    t, f = b(Ab, Cb) + b(Bb, Db), b(Ab, Db) + b(Bb, Cb)
    return float(t / (t + f))


res["additive_T_J"], res["additive_T_IH"] = T(J2), T(IH2)
res["additive_crosspair_J_max"] = float(max(np.abs(J2[np.ix_(Ab, Db)]).max(), np.abs(J2[np.ix_(Bb, Cb)]).max()))
res["additive_T_rank1_of_marginals"] = T(np.abs(J2.sum(1))[:, None] * np.abs(J2.sum(0))[None, :])
res["additive_sumJ_over_I"] = float(J2.sum() / I2[0])
res["additive_sumIH_over_I"] = float(IH2.sum() / I2[0])
json.dump(res, open("results2/verify_pairing.json", "w"), indent=1)
print(json.dumps(res, indent=1))
