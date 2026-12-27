"""Quick start: PM-SIG maps and the interaction matrix J for one Syn-X2 test signal.

Uses the trained network shipped in results2/ (seed 0), so no download is needed.
Runs on a CPU in about one minute:

    python quickstart.py

Syn-X2 couples the magnitude of band A with the phase of band C, and the magnitude of
band B with the phase of band D (Section III-A of the letter). The script prints the
two-player Shapley values of magnitude and phase, the phase-reliance index rho, and
how the interaction matrix J distributes its mass over the four cross-band blocks.
"""
import pickle
import jax, jax.numpy as jnp, numpy as np
import model as M
from data import synth_x2
from pmsig2 import dft_pair, baseline_phases, pmsig, rho
from interaction import CrossHessian
from aggregate_pairing import BANDS

ck = pickle.load(open("results2/model_synthX2_s0.pkl", "rb"))
params, A_ref, sel = ck["params"], jnp.asarray(ck["A_ref"]), ck["sel"]
Xtr, _, _ = synth_x2(4000, seed=100)              # training set: only its scale is needed
Xte, _, info = synth_x2(1000, seed=900)
Xte = Xte / Xtr.std()
i = int(sel[0])                                    # first explained test signal of seed 0
x = jnp.asarray(Xte[i])


def logits(z, act=jax.nn.relu):
    h = z[None, :]
    for W, b in params[:-1]:
        h = act(M._conv_circ(h, W, b))
    return h.mean(axis=1) @ params[-1][0] + params[-1][1]


analysis, synthesis, free = dft_pair(x.shape[0])
C = analysis(x)
A, Phi = jnp.abs(C), jnp.angle(C)
P = baseline_phases(jax.random.PRNGKey(0), Phi, free, 8)      # 8 surrogates (4 antithetic pairs)

# 1) PM-SIG maps for the predicted-class logit of the ReLU network (Algorithm 1)
c = int(jnp.argmax(logits(x)))
r = pmsig(lambda z: logits(z)[c], x, A_ref, None, analysis, synthesis, free, R=8, m=32, Phis_b=P)
phi_m, phi_p = float(r["mag"].sum()), float(r["pha"].sum())
print(f"signal {i}: A {'high' if info['hA'][i] else 'low'}, B {'high' if info['hB'][i] else 'low'}, "
      f"C and D coherent; predicted class {c}")
print(f"output change f(x) - f(x') = {float(r['fx'] - r['fbase']):+.3f}")
print(f"magnitude share {phi_m:+.3f}, phase share {phi_p:+.3f}, interaction I = {float(r['inter']):+.3f}")
print(f"phase-reliance index rho = {float(rho(phi_m, phi_p)):.2f}")

# 2) Interaction matrix J for the log-odds of the SoftPlus version of the network
sp = lambda z: jax.nn.softplus(10.0 * z) / 10.0
g = lambda a, ph, cc: (lambda z: z[cc] - z[1 - cc])(logits(synthesis(a * jnp.exp(1j * ph)), sp))
J, I_sp, _ = CrossHessian(g).matrix(A, A_ref, Phi, P[:2], c, S=8)
print(f"sum of J = {J.sum():+.3f}, interaction I of the smoothed network = {float(np.mean(I_sp)):+.3f}")
blk = {f"({R},{Q})": float(np.abs(J[np.ix_(BANDS[R], BANDS[Q])]).sum()) for R, Q in
       (("A", "C"), ("B", "D"), ("A", "D"), ("B", "C"))}
tot = sum(blk.values())
print("share of the absolute cross-band mass of J:",
      ", ".join(f"{k} {v / tot:.2f}" for k, v in blk.items()), "(true pairs: (A,C) and (B,D))")
