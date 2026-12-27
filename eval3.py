"""Bin-level deletion (surrogate and zero removal), noise stability, and DFT-LRP randomization.
Usage: python eval3.py TASK SEED N_SIG [rand] [datarand]

Methods: PM-SIG, M-first, P-first, CDIG-polar, polar G x I (all from pmsig2), DFT-LRP (lrp.py), random.
Bin score of a polar method = magnitude + phase attribution of the bin.
"""
import sys, os, json, pickle, time
import jax, jax.numpy as jnp, numpy as np
from scipy.stats import spearmanr
from pmsig2 import pmsig, cdig_polar, dft_pair, baseline_phases
from lrp import fcn_layers, circ_layers, conv_same, conv_circ, dft_basis, dft_lrp
from data import synth_task, load_ucr
from eval2 import load_bonn

task, seed, NSIG = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
DO_RAND = "rand" in sys.argv[4:]; DO_DATARAND = "datarand" in sys.argv[4:]
R, M_NODES, M_CDIG, CHUNK, R_DEL, NOISE = 16, 32, 128, 4, 8, 0.1
FR = np.linspace(0, 1, 21)
t0 = time.time()
ck = pickle.load(open(f"results2/model_{task}_s{seed}.pkl", "rb"))
CIRC = task in ("synthP", "synthM")
if CIRC:
    import model as Mc
    Xtr, ytr = synth_task(task[-1], 2000, seed=100 + seed); Xte, yte = synth_task(task[-1], 500, seed=900 + seed)
    P0 = ck["params"]
    logit = lambda P, x, c: Mc.logits(P, x)[c]
    layers = lambda P: circ_layers(P)
    conv_fn = conv_circ
    predict = lambda P, X: np.asarray(Mc.batched(P, jnp.asarray(X, jnp.float32)))
else:
    import model_fcn as F
    if task == "bonn":
        Xtr, ytr, Xte, yte, nc = load_bonn(seed); cw = len(ytr) / (nc * np.bincount(ytr)); epochs, bs = 40, 32
    elif task == "ECG5000":
        d = [np.loadtxt(os.path.join(os.environ.get("ECG5000_DIR", "data/ecg5000"), f"ECG5000_{p}.tsv")) for p in ("TRAIN", "TEST")]
        Xtr, ytr = d[0][:, 1:].astype(np.float32), d[0][:, 0].astype(int) - 1
        Xte, yte = d[1][:, 1:].astype(np.float32), d[1][:, 0].astype(int) - 1
        nc, cw, epochs, bs = 5, None, 300, 32
    else:
        Xtr, ytr, Xte, yte, nc = load_ucr(task); cw, epochs, bs = None, 300, 16
    P0 = (ck["params"], ck["state"])
    logit = lambda P, x, c: F.forward_batch(P[0], P[1], x[None, :], False)[0][0][c]
    layers = lambda P: fcn_layers(P[0], P[1])
    conv_fn = conv_same
    predict = lambda P, X: F.predict(P[0], P[1], np.asarray(X, np.float32))
A_ref = jnp.asarray(ck["A_ref"])
sel = np.asarray(ck["sel"])[::2][:NSIG]
Xe = Xte[sel]
cls = predict(P0, Xe).argmax(1)
n = Xe.shape[1]; K = n // 2 + 1
an, sy, fr = dft_pair(n)
M_re, M_im = dft_basis(n)
POL = ["pm", "mf", "pf", "cd", "gxi"]


@jax.jit
def core(P, x, c, Pb):
    f = lambda z: logit(P, z, c)
    r = pmsig(f, x, A_ref, None, an, sy, fr, R=R, m=M_NODES, Phis_b=Pb)
    cv, dv = layers(P)
    Rb, _, _ = dft_lrp(cv, dv, conv_fn, x, c, M_re, M_im)
    return dict(pm=(r["mag"], r["pha"]), mf=(r["mag_Mfirst"], r["pha_Mfirst"]), pf=(r["mag_Pfirst"], r["pha_Pfirst"]),
                gxi=(r["gxi_mag"], r["gxi_pha"]), lrp=Rb)


@jax.jit
def cd_chunk(P, x, c, Pb):
    return cdig_polar(lambda z: logit(P, z, c), x, A_ref, Pb, an, sy, m=M_CDIG)


@jax.jit
def lrp_only(P, x, c):
    cv, dv = layers(P)
    return dft_lrp(cv, dv, conv_fn, x, c, M_re, M_im)[0]


def explain(P, x, c, Pb):
    o = core(P, x, c, Pb)
    parts = [cd_chunk(P, x, c, Pb[i:i + CHUNK]) for i in range(0, R, CHUNK)]
    o = {k: (np.asarray(v[0]), np.asarray(v[1])) if isinstance(v, tuple) else np.asarray(v) for k, v in o.items()}
    o["cd"] = (np.asarray(sum(q["mag"] for q in parts) / len(parts)), np.asarray(sum(q["pha"] for q in parts) / len(parts)))
    return o


@jax.jit
def deletion(P, x, c, score, Pb8):
    """MoRF/LeRF curves for one bin-score vector, with surrogate removal and zero removal."""
    X = an(x)
    surX = A_ref[None, :] * jnp.exp(1j * Pb8)              # (R_DEL, K)
    f = lambda z: logit(P, z, c)

    def ranks(sc):
        o = jnp.argsort(-sc); return jnp.empty_like(o).at[o].set(jnp.arange(K))

    def curve(rank):
        def at(q):
            rem = rank < jnp.round(q * K)
            v_sur = jax.vmap(lambda S_: f(sy(jnp.where(rem, S_, X))))(surX).mean()
            v_zero = f(sy(jnp.where(rem, 0.0 + 0.0j, X)))
            return v_sur, v_zero
        return jax.vmap(at)(jnp.asarray(FR))
    morf = curve(ranks(score)); lerf = curve(ranks(-score))
    return dict(sur=(lerf[0] - morf[0]).mean(), zero=(lerf[1] - morf[1]).mean(),
                sur_morf=morf[0].mean(), zero_morf=morf[1].mean())


def bin_scores(o):
    s = {k: o[k][0] + o[k][1] for k in POL}
    s["lrp"] = o["lrp"]
    return s


def rho(M, P):
    return float(abs(P.sum()) / (abs(M.sum()) + abs(P.sum()) + 1e-12))


# optional models for DFT-LRP randomization
extra = {}
if DO_RAND and not CIRC:
    p_rand, _ = F.init(jax.random.PRNGKey(777 + seed), nc)
    pp = [dict(q) for q in P0[0]]
    for L in (3, 2, 1, 0):
        pp[L] = p_rand[L]
    extra["all"] = (pp, P0[1])
if DO_DATARAND and not CIRC:
    yperm = np.random.default_rng(4242 + seed).permutation(ytr)
    pr, sr = F.train(jax.random.PRNGKey(seed), Xtr, yperm, nc, epochs=epochs, bs=bs, class_weight=cw)
    extra["datarand"] = (pr, sr)
    print("datarand model train acc (permuted)", F.accuracy(pr, sr, Xtr, yperm), flush=True)

rows = []
rng = np.random.default_rng(31 + seed)
for i in range(len(Xe)):
    x_np = Xe[i]; x = jnp.asarray(x_np); c = int(cls[i])
    key = jax.random.PRNGKey(7000 + 97 * seed + i)
    Pb = baseline_phases(key, jnp.angle(an(x)), fr, R, True)
    o = explain(P0, x, c, Pb)
    sc = bin_scores(o)
    sc["random"] = rng.normal(size=K).astype(np.float32)
    row = {}
    for k, v in sc.items():
        d = deletion(P0, x, c, jnp.asarray(v), Pb[:R_DEL])
        for kk, vv in d.items():
            row[f"del_{kk}_{k}"] = float(vv)
    # stability under 20 dB white noise (same surrogate draws on the free bins)
    xn_np = (x_np + NOISE * x_np.std() * rng.normal(size=n)).astype(np.float32); xn = jnp.asarray(xn_np)
    Pbn = baseline_phases(key, jnp.angle(an(xn)), fr, R, True)
    on = explain(P0, xn, c, Pbn)
    scn = bin_scores(on)
    for k in POL:
        row[f"drho_{k}"] = abs(rho(*o[k]) - rho(*on[k]))
        row[f"rho_{k}"] = rho(*o[k])
    for k in POL + ["lrp"]:
        row[f"mapstab_{k}"] = float(spearmanr(np.abs(sc[k]), np.abs(scn[k])).statistic)
    for lab, Pm in extra.items():
        rl = np.asarray(lrp_only(Pm, x, c))
        row[f"rand_abs_{lab}"] = float(spearmanr(np.abs(sc["lrp"]), np.abs(rl)).statistic)
        row[f"rand_sgn_{lab}"] = float(spearmanr(sc["lrp"], rl).statistic)
    rows.append(row)
    if i % 5 == 0:
        print(task, seed, i, round(time.time() - t0), flush=True)
json.dump(dict(task=task, seed=seed, n_signals=len(Xe), rows=rows, time_s=time.time() - t0),
          open(f"results2/eval3_{task}_s{seed}.json", "w"))
print("done", task, seed, round(time.time() - t0), flush=True)
