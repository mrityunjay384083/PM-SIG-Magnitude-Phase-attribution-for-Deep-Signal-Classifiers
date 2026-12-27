"""Quadrature robustness of the Syn-X2 comparison (post hoc check, not pre-specified).
Usage: python robust_pairing.py SEED MODE
  MODE ih  : Integrated Hessians with a 256-node Gauss-Legendre rule (instead of 64) for 20 signals
             (the first 5 of each amplitude group)
  MODE j32 : J with S = 32 midpoint nodes per axis (instead of 16) for 4 signals (first of each group)
Same network, output, signals, and surrogates as run_pairing.py. Writes results2/robust_pairing_sSEED_MODE.json."""
import sys, json, pickle, time
import jax, jax.numpy as jnp, numpy as np
import model as M
from data import synth_x2
from pmsig2 import dft_pair, baseline_phases, wrap
from interaction import CrossHessian
from aggregate_pairing import T_matrix

seed, mode = int(sys.argv[1]), sys.argv[2]
ck = pickle.load(open(f"results2/model_synthX2_s{seed}.pkl", "rb")); p = ck["params"]; A_ref = ck["A_ref"]; sel = ck["sel"]
d = np.load(f"results2/pairing_synthX2_s{seed}.npz")
Xtr, _, _ = synth_x2(4000, seed=100 + seed); Xte, _, _ = synth_x2(1000, seed=900 + seed); Xte = Xte / Xtr.std()
sp = lambda z: jax.nn.softplus(10.0 * z) / 10.0


def logit(x):
    h = x[None, :]
    for W, b in p[:-1]:
        h = sp(M._conv_circ(h, W, b))
    return h.mean(axis=1) @ p[-1][0] + p[-1][1]


an, sy, fr = dft_pair(Xte.shape[1])
CH = CrossHessian(lambda a, ph, c: (lambda z: z[c] - z[1 - c])(logit(sy(a * jnp.exp(1j * ph)))))
pick = [g * 10 + j for g in range(4) for j in range(5)] if mode == "ih" else [0, 10, 20, 30]
out = []; t0 = time.time()
for n in pick:
    i = int(sel[n]); assert i == int(d["idx"][n])
    x = jnp.asarray(Xte[i]); C = an(x); A, Phi = jnp.abs(C), jnp.angle(C); c = int(d["cls"][n])
    P = baseline_phases(jax.random.PRNGKey(2000 + i), Phi, fr, 4)
    if mode == "ih":
        gx, gw = np.polynomial.legendre.leggauss(256); u = (gx + 1) / 2; wu = gw / 2 * (-u * np.log(u))
        dA = A - A_ref; Ms = []
        for Pb in P:
            dphi = wrap(Phi - Pb); G = 0.0
            for uq, wq in zip(u, wu):
                G = G + wq * CH.H(A_ref + uq * dA, Pb + uq * dphi, c)
            Ms.append(2.0 * np.asarray(dA[:, None] * G * dphi[None, :]))
        X = np.mean(Ms, 0); old = d["IH"][n]
    else:
        X, _, _ = CH.matrix(A, A_ref, Phi, P, c, S=32); old = d["J"][n]
    out.append(dict(n=n, idx=i, T_old=float(T_matrix(old[None])[0]), T_new=float(T_matrix(X[None])[0]),
                    total_old=float(old.sum()), total_new=float(X.sum()), I=float(d["I"][n]),
                    l1_rel_diff=float(np.abs(X - old).sum() / np.abs(X).sum())))
    print(out[-1], f"t {time.time() - t0:.0f}s", flush=True)
summ = dict(mode=mode, seed=seed, n=len(out), T_old_mean=float(np.mean([o["T_old"] for o in out])),
            T_new_mean=float(np.mean([o["T_new"] for o in out])),
            max_abs_T_change=float(max(abs(o["T_new"] - o["T_old"]) for o in out)),
            max_l1_rel_diff=float(max(o["l1_rel_diff"] for o in out)), signals=out)
json.dump(summ, open(f"results2/robust_pairing_s{seed}_{mode}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in summ.items() if k != "signals"}, indent=1))
