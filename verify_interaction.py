"""Numerical checks of the interaction decomposition on analytic models (double precision).

1. Separable model f = h1(|Fx|) + h2(angle Fx): J = 0 and I = 0.
2. Linear model f = w.x: J is diagonal (no cross-frequency coupling).
3. Coupled nonlinear model f = tanh(w.x) + (u.x)(v.x): sum J = I (quadrature error vs S),
   row sums of J = magnitude-map difference of the single orderings, column sums = phase-map
   difference, and the three-part decomposition f(x) - f(x') = sum mu + sum pi + sum J."""
import json
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, numpy as np
from pmsig2 import dft_pair, baseline_phases, pmsig
from interaction import interaction_matrix, marginal_interaction

N = 64
an, sy, fr = dft_pair(N)
K = N // 2 + 1
rng = np.random.default_rng(0)
x = jnp.asarray(rng.normal(size=N))
A_ref = jnp.asarray(np.abs(np.fft.rfft(rng.normal(size=(200, N)), axis=1)).mean(0))
Phis = baseline_phases(jax.random.PRNGKey(1), jnp.angle(an(x)), fr, 4)
w, u, v = (jnp.asarray(rng.normal(size=N)) / np.sqrt(N) for _ in range(3))
a1, b1, c1 = (jnp.asarray(rng.normal(size=K)) for _ in range(3))
out = {}

# 1. separable
f_sep = lambda z: jnp.sum(a1 * jnp.tanh(jnp.abs(jnp.fft.rfft(z)))) + jnp.sum(b1 * jnp.sin(jnp.angle(jnp.fft.rfft(z)) + c1))
J, I = interaction_matrix(f_sep, x, A_ref, Phis, an, sy, S=6)
out["separable"] = dict(max_abs_J=float(jnp.abs(J).max()), abs_I=float(abs(I)),
                        scale=float(abs(f_sep(x))))

# 2. linear
f_lin = lambda z: jnp.dot(w, z)
J, I = interaction_matrix(f_lin, x, A_ref, Phis, an, sy, S=6)
off = J - jnp.diag(jnp.diag(J))
out["linear"] = dict(max_abs_offdiag=float(jnp.abs(off).max()), max_abs_diag=float(jnp.abs(jnp.diag(J)).max()),
                     sumJ=float(J.sum()), I=float(I))

# 3. coupled nonlinear model
f_nl = lambda z: jnp.tanh(jnp.dot(w, z)) + jnp.dot(u, z) * jnp.dot(v, z)
res = pmsig(f_nl, x, A_ref, None, an, sy, fr, R=4, m=256, Phis_b=Phis)
iM, iP = marginal_interaction(res)
conv = {}
for S in (4, 8, 16, 32):
    J, I = interaction_matrix(f_nl, x, A_ref, Phis, an, sy, S=S)
    conv[S] = dict(rel_err_sumJ=float(abs(J.sum() - I) / abs(I)),
                   rel_err_rows=float(jnp.linalg.norm(J.sum(1) - iM) / jnp.linalg.norm(iM)),
                   rel_err_cols=float(jnp.linalg.norm(J.sum(0) - iP) / jnp.linalg.norm(iP)),
                   offdiag_share=float(jnp.abs(J - jnp.diag(jnp.diag(J))).sum() / jnp.abs(J).sum()))
mu, pi = res["mag_Mfirst"], res["pha_Pfirst"]
total = float(res["fx"] - res["fbase"])
out["nonlinear"] = dict(convergence=conv, I=float(I), sum_iotaM=float(iM.sum()), sum_iotaP=float(iP.sum()),
                        three_part_rel_err=float(abs(mu.sum() + pi.sum() + J.sum() - total) / abs(total)),
                        pmsig_vs_main_plus_half=float(jnp.linalg.norm(res["mag"] - (mu + 0.5 * iM)) / jnp.linalg.norm(res["mag"])))
json.dump(out, open("results2/verify_interaction.json", "w"), indent=1)
print(json.dumps(out, indent=1))
