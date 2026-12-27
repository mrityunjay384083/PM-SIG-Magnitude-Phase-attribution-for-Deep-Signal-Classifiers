"""Aggregate the context-robustness test -> results2/context_summary.json."""
import json, glob, numpy as np
from scipy.stats import spearmanr

TASKS = ["synthP", "synthM", "ECG5000", "bonn", "GunPoint"]
METH = ["pmsig", "mfirst", "pfirst", "cdig", "gxi"]
CTX = [("own", "own"), ("own", "sur"), ("ref", "own"), ("ref", "sur")]  # (phase context, magnitude context)
rho = lambda M, P: abs(P) / (abs(M) + abs(P) + 1e-12)
rng = np.random.default_rng(0)
S = {}
for t in TASKS:
    R, C = [], []
    for s in (0, 1, 2):
        R += json.load(open(f"results2/{t}_s{s}.json"))["rows"]
        C += json.load(open(f"results2/context_{t}_s{s}.json"))["rows"]
    assert len(R) == len(C)
    S[t] = {}
    E = {f"{a}-{b}": np.array([c[f"SP_{a}"] / (c[f"SP_{a}"] + c[f"SM_{b}"] + 1e-12) for c in C]) for a, b in CTX}
    for k in METH:
        r = np.array([rho(x[f"{k}_M"], x[f"{k}_P"]) for x in R])
        S[t][k] = {}
        for ctx, e in E.items():
            S[t][k][ctx] = float(spearmanr(r, e).statistic)
        vals = [S[t][k][c] for c in E]
        S[t][k]["mean"] = float(np.mean(vals)); S[t][k]["min"] = float(np.min(vals))
    # bootstrap: is PM-SIG's context-mean agreement different from each comparator's?
    rs = {k: np.array([rho(x[f"{k}_M"], x[f"{k}_P"]) for x in R]) for k in METH}
    for k in METH[1:]:
        diffs_mean, diffs_min = [], []
        for _ in range(1000):
            ii = rng.integers(0, len(R), len(R))
            a = [spearmanr(rs["pmsig"][ii], E[c][ii]).statistic for c in E]
            b = [spearmanr(rs[k][ii], E[c][ii]).statistic for c in E]
            diffs_mean.append(np.mean(a) - np.mean(b)); diffs_min.append(np.min(a) - np.min(b))
        S[t][f"diff_mean_vs_{k}"] = [float(np.nanpercentile(diffs_mean, 2.5)), float(np.nanpercentile(diffs_mean, 97.5))]
        S[t][f"diff_min_vs_{k}"] = [float(np.nanpercentile(diffs_min, 2.5)), float(np.nanpercentile(diffs_min, 97.5))]
json.dump(S, open("results2/context_summary.json", "w"), indent=1)
for t in TASKS:
    print("==", t)
    for k in METH:
        print(f"  {k:7s}", {c: round(S[t][k][c], 2) for c in ["own-own", "own-sur", "ref-own", "ref-sur", "mean", "min"]})
    print("  CI(PM-SIG minus X) mean:", {k: [round(v, 2) for v in S[t][f'diff_mean_vs_{k}']] for k in METH[1:]})
    print("  CI(PM-SIG minus X) min :", {k: [round(v, 2) for v in S[t][f'diff_min_vs_{k}']] for k in METH[1:]})
real = ["ECG5000", "bonn", "GunPoint"]
for grp, ts in (("all five", TASKS), ("real three", real), ("four (no Syn-M)", ["synthP", "ECG5000", "bonn", "GunPoint"])):
    print(grp, {k: (round(np.mean([S[t][k]["mean"] for t in ts]), 3), round(np.mean([S[t][k]["min"] for t in ts]), 3)) for k in METH})
