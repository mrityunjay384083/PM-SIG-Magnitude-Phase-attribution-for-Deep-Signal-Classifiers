"""Table III (evaluation summary as mean ranks) and the DFT-LRP row of Table IV."""
import json, numpy as np
S2 = json.load(open("results2/summary2.json")); C = json.load(open("results2/context_summary.json"))
E = json.load(open("results2/eval3_summary.json"))
T5 = ["synthP", "synthM", "ECG5000", "bonn", "GunPoint"]; T4 = ["synthP", "ECG5000", "bonn", "GunPoint"]
ROWS = [("pm", "pmsig", "PM-SIG"), ("mf", "mfirst", "M-first"), ("pf", "pfirst", "P-first"),
        ("cd", "cdig", "CDIG-polar"), ("gxi", "gxi", "G$\\times$I (polar)"), ("lrp", None, "DFT-LRP")]


def ranks(vals, higher=True):
    o = sorted(vals, key=lambda k: -vals[k] if higher else vals[k]); return {k: o.index(k) + 1 for k in vals}


def mean_rank(per_task):
    keys = per_task[0].keys()
    return {k: float(np.mean([r[k] for r in per_task])) for k in keys}


pol = [r for r in ROWS if r[1]]
cols = {}
cols["coef"] = mean_rank([ranks({a: S2[t][f"del_{b}"][0] for a, b, _ in pol}) for t in T5])
cols["bsur"] = mean_rank([ranks({a: E[t]["del_sur"][a][0] for a, _, _ in ROWS}) for t in T5])
cols["bzero"] = mean_rank([ranks({a: E[t]["del_zero"][a][0] for a, _, _ in ROWS}) for t in T5])
cols["cmean"] = mean_rank([ranks({a: C[t][b]["mean"] for a, b, _ in pol}) for t in T4])
cols["cmin"] = mean_rank([ranks({a: C[t][b]["min"] for a, b, _ in pol}) for t in T4])
cols["rstab"] = mean_rank([ranks({a: E[t]["drho"][a] for a, _, _ in pol}, higher=False) for t in T5])
cols["mstab"] = mean_rank([ranks({a: E[t]["mapstab"][a] for a, _, _ in ROWS}) for t in T5])
order = ["coef", "bsur", "bzero", "cmean", "cmin", "rstab", "mstab"]
lines = []
for a, b, name in ROWS:
    cells = []
    for c in order:
        v = cols[c].get(a)
        cells.append("---" if v is None else f"{v:.1f}")
    lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
open("paper2/tab_summary.tex", "w").write("\n".join(lines) + "\n")
print(open("paper2/tab_summary.tex").read())
# numbers quoted in the text
ctx = {b: (np.mean([C[t][b]["mean"] for t in T4]), np.mean([C[t][b]["min"] for t in T4])) for _, b, _ in pol}
print("context mean/min over four tasks:", {k: (round(m, 2), round(w, 2)) for k, (m, w) in ctx.items()})
real = ["ECG5000", "bonn", "GunPoint"]
ctxr = {b: (np.mean([C[t][b]["mean"] for t in real]), np.mean([C[t][b]["min"] for t in real])) for _, b, _ in pol}
print("context mean/min over real tasks:", {k: (round(m, 2), round(w, 2)) for k, (m, w) in ctxr.items()})
print("map stability mean over tasks:", {a: round(np.mean([E[t]['mapstab'][a] for t in T5]), 2) for a, _, _ in ROWS})
# DFT-LRP row for Table IV (same column layout as tab_sanity)
lr = {t: E[t]["lrp_rand_all"] for t in ["ECG5000", "bonn", "GunPoint"]}
dr = {t: E[t]["lrp_rand_datarand"] for t in ["ECG5000", "GunPoint"]}
sgn = np.mean([lr[t]["sgn_med"] for t in lr])
row = (f"DFT-LRP & {lr['ECG5000']['abs_med']:.2f} & {lr['bonn']['abs_med']:.2f} & {lr['GunPoint']['abs_med']:.2f} & "
       f"{dr['ECG5000']['abs_med']:.2f} & {dr['GunPoint']['abs_med']:.2f} & {sgn:.2f} & --- \\\\")
print(row)
json.dump(dict(cols=cols, ctx4=ctx, ctx_real=ctxr, lrp_row=row), open("results2/tables3.json", "w"), indent=1)
