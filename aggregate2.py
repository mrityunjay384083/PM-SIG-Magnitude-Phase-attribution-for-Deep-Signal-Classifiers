"""Aggregate revised results -> results2/summary2.json and printed overview."""
import json, glob, numpy as np
from scipy.stats import spearmanr

NAMES = ["synthP", "synthM", "ECG5000", "bonn", "GunPoint", "synthX"]
METH = ["pmsig", "mfirst", "pfirst", "cdig", "gxi"]
rho = lambda M, P: abs(P) / (abs(M) + abs(P) + 1e-12)
rng = np.random.default_rng(0)
S = {}
for nm in NAMES:
    files = sorted(glob.glob(f"results2/{nm}_s[0-9].json"))
    if not files:
        continue
    seeds, rows_all = [], []
    for fn in files:
        d = json.load(open(fn)); R = d["rows"]; rows_all += R
        tg = np.array([r["target"] for r in R]); ok = np.abs(tg) > 1e-3
        tot = np.array([r["pmsig_M"] + r["pmsig_P"] for r in R])
        ce = np.abs(tot - tg)[ok] / np.abs(tg[ok])
        rp = np.array([rho(r["pmsig_M"], r["pmsig_P"]) for r in R])
        rmf = np.array([rho(r["mfirst_M"], r["mfirst_P"]) for r in R])
        rpf = np.array([rho(r["pfirst_M"], r["pfirst_P"]) for r in R])
        inter = np.array([abs(r["inter"]) / (abs(r["pmsig_M"]) + abs(r["pmsig_P"]) + 1e-12) for r in R])
        conflict = np.array([r["pmsig_M"] * r["pmsig_P"] < 0 for r in R])
        e = np.array([r["dP"] / (r["dP"] + r["dM"] + 1e-12) for r in R])
        sd = dict(acc=d["acc"], bacc=d["bacc"], acc_ps=d["acc_ps"], acc_mr=d["acc_mr"],
                  ce_med=float(np.median(ce)), rho=float(rp.mean()), inter_med=float(np.median(inter)),
                  conflict=float(conflict.mean()), ordgap=float(np.abs(rmf - rpf).mean()))
        for k in METH:
            rk = np.array([rho(r[f"{k}_M"], r[f"{k}_P"]) for r in R])
            sd[f"rho_{k}"] = float(rk.mean())
            sd[f"ext_{k}"] = float(spearmanr(rk, e).statistic)
            mo = np.array([r[f"morf_{k}"] for r in R]); le = np.array([r[f"lerf_{k}"] for r in R])
            sd[f"del_{k}"] = float((le - mo).mean())
        sd["del_random_morf"] = float(np.array([r["morf_random"] for r in R]).mean())
        sd["del_pmsig_morf"] = float(np.array([r["morf_pmsig"] for r in R]).mean())
        seeds.append(sd)
    agg = {k: (float(np.mean([s[k] for s in seeds])), float(np.std([s[k] for s in seeds]))) for k in seeds[0]}
    # pooled external consistency with bootstrap CI (samples pooled over seeds)
    e = np.array([r["dP"] / (r["dP"] + r["dM"] + 1e-12) for r in rows_all])
    erev = np.array([r["dP2"] / (r["dP2"] + r["dM2"] + 1e-12) for r in rows_all])
    for k in METH:
        rk = np.array([rho(r[f"{k}_M"], r[f"{k}_P"]) for r in rows_all])
        point = spearmanr(rk, e).statistic
        bs = []
        for _ in range(1000):
            ii = rng.integers(0, len(rk), len(rk)); bs.append(spearmanr(rk[ii], e[ii]).statistic)
        agg[f"extpool_{k}"] = (float(point), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5)))
        agg[f"extrev_{k}"] = float(spearmanr(rk, erev).statistic)
    # paired bootstrap: PM-SIG minus each comparator
    rp = np.array([rho(r["pmsig_M"], r["pmsig_P"]) for r in rows_all])
    for k in METH[1:]:
        rk = np.array([rho(r[f"{k}_M"], r[f"{k}_P"]) for r in rows_all])
        bs = []
        for _ in range(1000):
            ii = rng.integers(0, len(rk), len(rk))
            bs.append(spearmanr(rp[ii], e[ii]).statistic - spearmanr(rk[ii], e[ii]).statistic)
        agg[f"extdiff_{k}"] = (float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5)))
    agg["n_seeds"] = len(seeds); agg["n_samples"] = len(rows_all)
    S[nm] = agg
json.dump(S, open("results2/summary2.json", "w"), indent=1)
for nm, a in S.items():
    print(f"== {nm}  seeds={a['n_seeds']} n={a['n_samples']}")
    print("  acc %.3f bacc %.3f | ps %.3f mr %.3f | CE %.4f | rho %.3f inter %.3f conflict %.2f gap %.3f" % (
        a["acc"][0], a["bacc"][0], a["acc_ps"][0], a["acc_mr"][0], a["ce_med"][0], a["rho"][0],
        a["inter_med"][0], a["conflict"][0], a["ordgap"][0]))
    print("  ext pooled:", {k: tuple(round(v, 2) for v in a[f"extpool_{k}"]) for k in METH})
    print("  ext 2x-strength:", {k: round(a[f"extrev_{k}"], 2) for k in METH})
    print("  diff CI:", {k: tuple(round(v, 2) for v in a[f"extdiff_{k}"]) for k in METH[1:]})
    print("  del:", {k: round(a[f"del_{k}"][0], 2) for k in METH}, "morf pmsig/rand", round(a["del_pmsig_morf"][0], 2), round(a["del_random_morf"][0], 2))
