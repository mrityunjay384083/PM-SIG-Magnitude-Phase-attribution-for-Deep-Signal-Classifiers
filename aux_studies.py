"""Auxiliary studies on the seed-0 FCN models. Usage: python aux_studies.py MODE
MODE in {variance, ablation, sanity, stft}."""
import sys, json, pickle, time, os
import jax, jax.numpy as jnp, numpy as np
from scipy.stats import spearmanr
import model_fcn as F
from pmsig2 import pmsig, dft_pair, stft_pair, rho
from eval2 import load_bonn

mode = sys.argv[1]
t0 = time.time()


def load(name):
    ck = pickle.load(open(f"results2/model_{name}_s0.pkl", "rb"))
    res = json.load(open(f"results2/{name}_s0.json"))
    if name == "bonn":
        Xtr, ytr, Xte, yte, nc = load_bonn(0)
    else:
        d = [np.loadtxt(os.path.join(os.environ.get("ECG5000_DIR", "data/ecg5000"), f"ECG5000_{p}.tsv")) for p in ("TRAIN", "TEST")]
        Xtr, Xte = d[0][:, 1:].astype(np.float32), d[1][:, 1:].astype(np.float32)
        yte = d[1][:, 0].astype(int) - 1
    p, s = ck["params"], ck["state"]
    Xe = Xte[ck["sel"]]
    cls = F.predict(p, s, Xe).argmax(1)
    return p, s, Xtr, Xe, cls, ck["A_ref"], res


def runner(p, s, A_ref, an, sy, fr, R, antithetic, m=32):
    lg = F.make_logits(p, s)
    return jax.jit(lambda x, c, k: pmsig(lambda z: lg(z)[c], x, jnp.asarray(A_ref), k, an, sy, fr,
                                         R=R, m=m, antithetic=antithetic))


out = {}
if mode == "variance":
    p, s, Xtr, Xe, cls, A_ref, _ = load("bonn")
    an, sy, fr = dft_pair(Xe.shape[1])
    for anti in (False, True):
        for R in (4, 8, 16):
            run = runner(p, s, A_ref, an, sy, fr, R, anti)
            rel, drho = [], []
            for i in range(10):
                x = jnp.asarray(Xe[i]); c = int(cls[i])
                r1 = run(x, c, jax.random.PRNGKey(100 + i)); r2 = run(x, c, jax.random.PRNGKey(900 + i))
                v1 = np.concatenate([r1["mag"], r1["pha"]]); v2 = np.concatenate([r2["mag"], r2["pha"]])
                rel.append(np.linalg.norm(v1 - v2) / (0.5 * (np.linalg.norm(v1) + np.linalg.norm(v2))))
                drho.append(abs(rho(float(r1["mag"].sum()), float(r1["pha"].sum())) -
                                rho(float(r2["mag"].sum()), float(r2["pha"].sum()))))
            out[f"{'anti' if anti else 'plain'}_R{R}"] = dict(rel_median=float(np.median(rel)),
                                                             drho_median=float(np.median(drho)),
                                                             drho_mean=float(np.mean(drho)))
            print(anti, R, out[f"{'anti' if anti else 'plain'}_R{R}"], round(time.time() - t0), flush=True)

elif mode == "ablation":
    for name in ("bonn", "ECG5000"):
        p, s, Xtr, Xe, cls, A_mean, res = load(name)
        an, sy, fr = dft_pair(Xe.shape[1])
        Atr = np.abs(np.fft.rfft(Xtr, axis=1))
        A_med = np.median(Atr, 0)
        A_flat = np.full_like(A_mean, np.sqrt((A_mean ** 2).mean()))
        e = np.array([r["dP"] / (r["dP"] + r["dM"] + 1e-12) for r in res["rows"]])
        rho_main = np.array([rho(r["pmsig_M"], r["pmsig_P"]) for r in res["rows"]])
        out[name] = {"mean": dict(mean_rho=float(rho_main.mean()),
                                  sp_ext=float(spearmanr(rho_main, e).statistic))}
        for lab, Ar in (("median", A_med), ("flat", A_flat)):
            run = runner(p, s, Ar, an, sy, fr, 16, True)
            rr = []
            for i in range(len(Xe)):
                r = run(jnp.asarray(Xe[i]), int(cls[i]), jax.random.PRNGKey(1000 + i))
                rr.append(rho(float(r["mag"].sum()), float(r["pha"].sum())))
            rr = np.array(rr)
            out[name][lab] = dict(mean_rho=float(rr.mean()),
                                  sp_with_mean=float(spearmanr(rr, rho_main).statistic),
                                  mean_abs_diff=float(np.abs(rr - rho_main).mean()),
                                  sp_ext=float(spearmanr(rr, e).statistic))
            print(name, lab, out[name][lab], round(time.time() - t0), flush=True)

elif mode == "sanity":
    p, s, Xtr, Xe, cls, A_ref, _ = load("bonn")
    an, sy, fr = dft_pair(Xe.shape[1])
    p_rand, _ = F.init(jax.random.PRNGKey(777), 3)
    levels = {"none": [], "dense": [3], "dense+conv3": [3, 2], "dense+conv3+conv2": [3, 2, 1], "all": [3, 2, 1, 0]}
    base = None; out = {}
    attrs = {}
    for lab, layers in levels.items():
        pp = [dict(q) for q in p]
        for L in layers:
            pp[L] = p_rand[L]
        run = runner(pp, s, A_ref, an, sy, fr, 8, True)
        attrs[lab] = []
        for i in range(30):
            r = run(jnp.asarray(Xe[i]), int(cls[i]), jax.random.PRNGKey(i))
            attrs[lab].append(np.concatenate([np.abs(r["mag"]), np.abs(r["pha"])]))
        if lab != "none":
            sp = [spearmanr(a, b).statistic for a, b in zip(attrs["none"], attrs[lab])]
            out[lab] = dict(spearman_median=float(np.median(sp)), spearman_mean=float(np.mean(sp)))
            print(lab, out[lab], round(time.time() - t0), flush=True)

elif mode == "stft":
    p, s, Xtr, Xe, cls, A_ref, res = load("bonn")
    n = Xe.shape[1]
    an, sy, fr = stft_pair(n, 64, 32)
    A_st = np.asarray(jnp.abs(jax.vmap(an)(jnp.asarray(Xtr[:2000])))).mean(0)
    run = runner(p, s, A_st, an, sy, fr, 16, True)
    ce, rs, maps = [], [], []
    for i in range(len(Xe)):
        r = run(jnp.asarray(Xe[i]), int(cls[i]), jax.random.PRNGKey(3000 + i))
        tgt = float(r["fx"] - r["fbase"])
        M, P = np.asarray(r["mag"]), np.asarray(r["pha"])
        ce.append(abs(M.sum() + P.sum() - tgt) / (abs(tgt) + 1e-12))
        rs.append(rho(M.sum(), P.sum()))
        maps.append(dict(M_t=M.sum(1).tolist(), P_t=P.sum(1).tolist(), cls=int(cls[i]),
                         true=int(res["rows"][i]["true"])))
    rho_dft = np.array([rho(r["pmsig_M"], r["pmsig_P"]) for r in res["rows"]])
    out = dict(ce_median=float(np.median(ce)), mean_rho_stft=float(np.mean(rs)),
               mean_rho_dft=float(rho_dft.mean()),
               sp_stft_dft=float(spearmanr(rs, rho_dft).statistic), rho_stft=list(map(float, rs)),
               maps=maps, hop=32, win=64, fs=173.61)
    print({k: v for k, v in out.items() if k not in ("maps", "rho_stft")}, round(time.time() - t0), flush=True)

json.dump(out, open(f"results2/aux_{mode}.json", "w"))
