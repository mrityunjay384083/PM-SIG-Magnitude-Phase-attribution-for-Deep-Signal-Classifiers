"""Aggregate eval3 results -> results2/eval3_summary.json and printed overview."""
import json, glob, numpy as np

TASKS = ["synthP", "synthM", "ECG5000", "bonn", "GunPoint"]
DEL = ["pm", "mf", "pf", "cd", "gxi", "lrp", "random"]
POL = ["pm", "mf", "pf", "cd", "gxi"]
rng = np.random.default_rng(0)
S = {}
for t in TASKS:
    files = sorted(glob.glob(f"results2/eval3_{t}_s[0-9].json"))
    if not files:
        continue
    D = [json.load(open(f)) for f in files]
    rows = sum([d["rows"] for d in D], [])
    S[t] = {"seeds": [d["seed"] for d in D], "n": len(rows)}
    for op in ("sur", "zero"):
        per_seed = {k: [np.mean([r[f"del_{op}_{k}"] for r in d["rows"]]) for d in D] for k in DEL}
        S[t][f"del_{op}"] = {k: (float(np.mean(v)), float(np.std(v))) for k, v in per_seed.items()}
        means = {k: np.mean([r[f"del_{op}_{k}"] for r in rows]) for k in DEL if k != "random"}
        order = sorted(means, key=lambda k: -means[k])
        S[t][f"rank_{op}"] = {k: order.index(k) + 1 for k in means}
        S[t][f"morf_{op}_vs_random"] = {k: float(np.mean([r[f"del_{op}_morf_{k}"] for r in rows])) for k in DEL}
    S[t]["drho"] = {k: float(np.median([r[f"drho_{k}"] for r in rows])) for k in POL}
    S[t]["drho_mean"] = {k: float(np.mean([r[f"drho_{k}"] for r in rows])) for k in POL}
    pm = np.array([r["drho_pm"] for r in rows])
    S[t]["drho_ci_pm_minus"] = {}
    for k in POL[1:]:
        o = np.array([r[f"drho_{k}"] for r in rows]); bs = []
        for _ in range(2000):
            ii = rng.integers(0, len(pm), len(pm)); bs.append(np.mean(pm[ii] - o[ii]))
        S[t]["drho_ci_pm_minus"][k] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    S[t]["mapstab"] = {k: float(np.nanmedian([r[f"mapstab_{k}"] for r in rows])) for k in POL + ["lrp"]}
    for lab in ("all", "datarand"):
        v = [r[f"rand_abs_{lab}"] for r in rows if f"rand_abs_{lab}" in r]
        if v:
            S[t][f"lrp_rand_{lab}"] = dict(abs_med=float(np.median(v)),
                                         sgn_med=float(np.median([r[f"rand_sgn_{lab}"] for r in rows if f"rand_sgn_{lab}" in r])),
                                         n=len(v))
json.dump(S, open("results2/eval3_summary.json", "w"), indent=1)
for t, s in S.items():
    print(f"== {t} seeds={s['seeds']} n={s['n']}")
    for op in ("sur", "zero"):
        print(f"  del_{op}:", {k: round(v[0], 2) for k, v in s[f'del_{op}'].items()}, "rank:", s[f"rank_{op}"])
    print("  drho median:", {k: round(v, 3) for k, v in s["drho"].items()}, " mean:", {k: round(v, 3) for k, v in s["drho_mean"].items()})
    print("  CI mean(drho_pm - drho_k):", {k: [round(a, 3) for a in v] for k, v in s["drho_ci_pm_minus"].items()})
    print("  map stability:", {k: round(v, 2) for k, v in s["mapstab"].items()})
    for lab in ("all", "datarand"):
        if f"lrp_rand_{lab}" in s:
            print(f"  DFT-LRP rand {lab}:", s[f"lrp_rand_{lab}"])
done = [t for t in S]
for op in ("sur", "zero"):
    print(f"mean rank ({op}) over {done}:", {k: round(np.mean([S[t][f'rank_{op}'][k] for t in done]), 2) for k in DEL if k != "random"})
print("mean median-drho over tasks:", {k: round(np.mean([S[t]['drho'][k] for t in done]), 3) for k in POL})
print("mean map stability over tasks:", {k: round(np.mean([S[t]['mapstab'][k] for t in done]), 3) for k in POL + ['lrp']})
