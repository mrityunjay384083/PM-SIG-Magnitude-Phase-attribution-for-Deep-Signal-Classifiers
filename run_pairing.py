"""Syn-X2 pairing test, as pre-specified in results2/synthX2_preregistration.md.

Usage: python run_pairing.py SEED
Trains the circular CNN on Syn-X2 (if no checkpoint exists) and explains the log-odds of the
predicted class of its SoftPlus version (beta = 10) for 40 test signals with both phase bands
coherent (10 per magnitude combination). For each signal it stores five magnitude-by-phase
matrices (interaction matrix J, Integrated Hessians, local cross-Hessian x input, product of
the PM-SIG maps, product of the marginal interaction maps), the interaction I of the four
coalition values, and band-level corner interactions of the network (validity reference).
Writes results2/model_synthX2_sSEED.pkl and results2/pairing_synthX2_sSEED.npz."""
import sys, os, time, json, pickle
import jax, jax.numpy as jnp, numpy as np
import model as M
from data import synth_x2
from pmsig2 import dft_pair, baseline_phases, pmsig, wrap
from interaction import CrossHessian, marginal_interaction

seed = int(sys.argv[1])
S, R, BETA, NIH, PER = 16, 4, 10.0, 64, 10
BANDS = dict(A=np.arange(7, 26), D=np.arange(27, 46), C=np.arange(47, 66), B=np.arange(67, 86))
t0 = time.time()
Xtr, ytr, itr = synth_x2(4000, seed=100 + seed)
Xte, yte, ite = synth_x2(1000, seed=900 + seed)
sd = float(Xtr.std()); Xtr, Xte = Xtr / sd, Xte / sd
N = Xtr.shape[1]; K = N // 2 + 1
ck_path = f"results2/model_synthX2_s{seed}.pkl"
if os.path.exists(ck_path):
    params = pickle.load(open(ck_path, "rb"))["params"]
else:
    params = jax.device_get(M.train(jax.random.PRNGKey(seed), Xtr, ytr, 2, epochs=60, bs=64))
print(f"trained in {time.time() - t0:.0f}s", flush=True)
p = params
A_ref = np.abs(np.fft.rfft(Xtr, axis=1)).mean(0).astype(np.float32)


def logit(x, act):
    h = x[None, :]
    for W, b in p[:-1]:
        h = act(M._conv_circ(h, W, b))
    return h.mean(axis=1) @ p[-1][0] + p[-1][1]


relu = jax.nn.relu
sp = lambda z: jax.nn.softplus(BETA * z) / BETA
LB = jax.jit(jax.vmap(lambda x: (logit(x, relu), logit(x, sp))))
zr, zs = (np.asarray(v) for v in LB(jnp.asarray(Xte)))
pr, ps = zr.argmax(1), zs.argmax(1)
bs_ = ite["s1"] + ite["s2"]; dec = bs_ != 0
check = dict(acc_relu=float((pr == yte).mean()), acc_sp=float((ps == yte).mean()),
             bayes_agree_relu=float((pr[dec] == (bs_[dec] > 0)).mean()),
             bayes_agree_sp=float((ps[dec] == (bs_[dec] > 0)).mean()),
             bayes_acc_draws=float(np.mean(np.where(dec, (bs_ > 0) == yte, 0.5))))
print(check, flush=True)

sel = np.concatenate([np.where((ite["cohC"] == 1) & (ite["cohD"] == 1) & (ite["hA"] == a) & (ite["hB"] == b))[0][:PER]
                      for a in (0, 1) for b in (0, 1)])
pickle.dump(dict(params=p, A_ref=A_ref, sel=sel, sd=sd, check=check), open(ck_path, "wb"))

an, sy, fr = dft_pair(N)
lo_t = lambda x, c, act: (lambda z: z[c] - z[1 - c])(logit(x, act))
g = lambda a, ph, c: lo_t(sy(a * jnp.exp(1j * ph)), c, sp)
CH = CrossHessian(g)
pm = jax.jit(lambda x, c, P: pmsig(lambda z: lo_t(z, c, sp), x, jnp.asarray(A_ref), None, an, sy, fr,
                                   R=R, m=32, Phis_b=P))
gx, gw = np.polynomial.legendre.leggauss(NIH)
u = (gx + 1) / 2; wu = gw / 2 * (-u * np.log(u))                  # sum(wu) = 1/4
gx2, gw2 = np.polynomial.legendre.leggauss(2 * NIH)
u2 = (gx2 + 1) / 2; wu2 = gw2 / 2 * (-u2 * np.log(u2))


def ih(A, Phi, P, c, uu, ww):
    """Integrated Hessians, magnitude-phase block (both symmetric halves), averaged over surrogates."""
    dA = A - A_ref; out = []
    for Pb in P:
        dphi = wrap(Phi - Pb); G = 0.0
        for uq, wq in zip(uu, ww):
            G = G + wq * CH.H(A_ref + uq * dA, Pb + uq * dphi, c)
        out.append(2.0 * np.asarray(dA[:, None] * G * dphi[None, :]))
    return np.mean(out, 0)


masks = {k: np.isin(np.arange(K), v).astype(np.float32) for k, v in BANDS.items()}
keys = ("idx", "cls", "hA", "hB", "s1", "s2", "y", "lodds", "J", "IH", "LOC", "mag", "pha", "iotaM", "iotaP",
        "I", "sumJ", "fx", "fbase", "corner", "ih_conv")
out = {k: [] for k in keys}
for n, i in enumerate(sel):
    x = jnp.asarray(Xte[i]); Cx = an(x); A, Phi = jnp.abs(Cx), jnp.angle(Cx)
    c = int(ps[i])
    P = baseline_phases(jax.random.PRNGKey(2000 + int(i)), Phi, fr, R)
    r = pm(x, c, P); iM, iP = marginal_interaction(r)
    J, Isp, sums = CH.matrix(A, A_ref, Phi, P, c, S=S)
    IH = ih(A, Phi, P, c, u, wu)
    conv = np.nan
    if n % PER == 0:                                               # quadrature check of IH (one signal per group)
        IH2 = ih(A, Phi, P, c, u2, wu2)
        conv = float(np.abs(IH2 - IH).sum() / np.abs(IH2).sum())
    Hl = np.asarray(CH.H(A, Phi, c))
    LOC = np.mean([np.asarray((A - A_ref)[:, None] * Hl * wrap(Phi - Pb)[None, :]) for Pb in P], 0)
    # band-level corner interactions of the network: [context (signal, baseline), R (A, B), Q (C, D)]
    cor = np.zeros((2, 2, 2))
    for ri, Rb in enumerate(("A", "B")):
        mR = masks[Rb]
        for qi, Qb in enumerate(("C", "D")):
            mQ = masks[Qb]; vs, vb = [], []
            for Pb in P:
                a_noR = A * (1 - mR) + A_ref * mR; ph_noQ = Phi * (1 - mQ) + Pb * mQ
                vs.append(float(CH.g(A, Phi, c) - CH.g(a_noR, Phi, c) - CH.g(A, ph_noQ, c) + CH.g(a_noR, ph_noQ, c)))
                a_R = A_ref * (1 - mR) + A * mR; ph_Q = Pb * (1 - mQ) + Phi * mQ
                vb.append(float(CH.g(a_R, ph_Q, c) - CH.g(a_R, Pb, c) - CH.g(A_ref, ph_Q, c) + CH.g(A_ref, Pb, c)))
            cor[0, ri, qi], cor[1, ri, qi] = np.mean(vs), np.mean(vb)
    vals = dict(idx=int(i), cls=c, hA=int(ite["hA"][i]), hB=int(ite["hB"][i]), s1=int(ite["s1"][i]), s2=int(ite["s2"][i]),
                y=int(yte[i]), lodds=float(zs[i, c] - zs[i, 1 - c]), J=J.astype(np.float32), IH=IH.astype(np.float32),
                LOC=LOC.astype(np.float32), mag=r["mag"], pha=r["pha"], iotaM=iM, iotaP=iP, I=Isp.mean(),
                sumJ=sums.mean(), fx=float(r["fx"]), fbase=float(r["fbase"]), corner=cor, ih_conv=conv)
    for k, v in vals.items():
        out[k].append(np.asarray(v))
    if n % 5 == 0:
        print(f"s{seed} signal {n}: I {vals['I']:.3f} sumJ {vals['sumJ']:.3f} sumIH {IH.sum():.3f} "
              f"t {time.time() - t0:.0f}s", flush=True)
np.savez_compressed(f"results2/pairing_synthX2_s{seed}.npz", S=S, R=R, beta=BETA, NIH=NIH,
                    check=json.dumps(check), **{k: np.stack(v) for k, v in out.items()})
print("done", seed, round(time.time() - t0), "s", flush=True)
