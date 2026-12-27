"""Aggregate extended sanity checks -> results2/sanity2_summary.json and a LaTeX table body."""
import json, glob, numpy as np
from scipy.stats import spearmanr

TASKS = ["ECG5000", "bonn", "GunPoint"]
METH = ["pm", "mf", "pf", "cd", "gxi", "grad", "tig"]
NAME = {"pm": "PM-SIG", "mf": "M-first", "pf": "P-first", "cd": "CDIG-polar", "gxi": "G$\\times$I (polar)",
        "grad": "Gradient (polar)", "tig": "IG (time)"}
S = {}
for t in TASKS:
    files = sorted(glob.glob(f"results2/sanity2_{t}_s[0-9].json"))
    if not files:
        continue
    D = [json.load(open(f)) for f in files]
    levels = [l for l in D[0]["levels"]]
    S[t] = {"seeds": [d["seed"] for d in D], "n_signals": sum(d["n_signals"] for d in D),
            "info": {d["seed"]: d["info"] for d in D}}
    for lab in levels:
        rows = sum([d["rows"][lab] for d in D if lab in d["rows"]], [])
        if not rows:
            continue
        S[t][lab] = {}
        for k in METH:
            a = np.array([r[f"abs_{k}"] for r in rows]); s = np.array([r[f"sgn_{k}"] for r in rows])
            S[t][lab][k] = dict(abs_med=float(np.nanmedian(a)), abs_q1=float(np.nanpercentile(a, 25)),
                                abs_q3=float(np.nanpercentile(a, 75)), sgn_med=float(np.nanmedian(s)), n=len(a))
        # scalar index: agreement of per-signal rho with the trained model
        base = sum([d["rows"]["trained"] for d in D if lab in d["rows"]], [])
        for k in ["pm", "mf", "pf", "cd", "gxi", "grad"]:
            rb = np.array([r[f"rho_{k}"] for r in base]); rl = np.array([r[f"rho_{k}"] for r in rows])
            S[t][lab][k]["rho_spearman"] = float(spearmanr(rb, rl).statistic) if lab != "trained" else 1.0
            S[t][lab][k]["rho_absdiff_med"] = float(np.median(np.abs(rb - rl)))
    prox = sum([d["proxy"] for d in D], [])
    S[t]["proxy"] = {k: float(np.nanmedian([p[k] for p in prox])) for k in METH}
json.dump(S, open("results2/sanity2_summary.json", "w"), indent=1)

for t in S:
    print(f"== {t} seeds={S[t]['seeds']} n={S[t]['n_signals']} info={S[t]['info']}")
    for lab in ["dense", "conv3", "conv2", "all", "datarand"]:
        if lab in S[t]:
            print(f"  {lab:9s} abs:", {k: round(S[t][lab][k]['abs_med'], 2) for k in METH})
            print(f"  {'':9s} sgn:", {k: round(S[t][lab][k]['sgn_med'], 2) for k in METH})
            print(f"  {'':9s} rho-sp:", {k: round(S[t][lab][k]['rho_spearman'], 2) for k in METH[:-1]},
                  "|drho|:", {k: round(S[t][lab][k]['rho_absdiff_med'], 2) for k in METH[:-1]})
    print("  proxy:", {k: round(v, 2) for k, v in S[t]["proxy"].items()})

# LaTeX rows: full randomization (abs) per task, label permutation (abs) per task, proxy (mean over tasks)
lines = []
for k in METH:
    cells = []
    for t in TASKS:
        cells.append(f"{S[t]['all'][k]['abs_med']:.2f}" if t in S and "all" in S[t] else "--")
    for t in ["ECG5000", "GunPoint"]:
        cells.append(f"{S[t]['datarand'][k]['abs_med']:.2f}" if t in S and "datarand" in S[t] else "--")
    cells.append(f"{np.mean([S[t]['all'][k]['sgn_med'] for t in S if 'all' in S[t]]):.2f}")
    cells.append(f"{np.mean([S[t]['proxy'][k] for t in S]):.2f}")
    lines.append(f"{NAME[k]} & " + " & ".join(cells) + " \\\\")
open("paper2/tab_sanity.tex", "w").write("\n".join(lines) + "\n")
print(open("paper2/tab_sanity.tex").read())
