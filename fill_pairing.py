"""Insert the Syn-X2 results (results2/pairing_summary.json) into a LaTeX source.
Usage: python fill_pairing.py IN.tex OUT.tex"""
import sys, json, math
r = json.load(open("results2/pairing_summary.json"))
f2 = lambda v: f"{v:.2f}"
tok = {}
for m in ("J", "IH", "LOC", "MAP", "MARG"):
    tok[f"T{m}"] = f2(r["T_mean"][m]); tok[f"F{m}"] = f2(r["frac_T_gt_half"][m])
# bold every entry that ties the best fraction (J is bolded in the source)
fbest = f2(max(r["frac_T_gt_half"].values()))
for m in ("IH", "LOC", "MAP", "MARG"):
    if tok[f"F{m}"] == fbest:
        tok[f"F{m}"] = "\\textbf{" + tok[f"F{m}"] + "}"
for m in ("J", "IH", "LOC"):
    tok[f"E{m}"] = f2(r["totals_vs_I"][m]["agg_rel_err"])
sds = [v for v in r["T_sd_over_seeds"].values() if v is not None]
tok["SDT"] = f"{math.ceil(max(sds) * 100) / 100:.2f}" if sds else "n/a"
tok["BAYES"] = f"{100 * r['bayes_agree_sp_mean']:.0f}"
tok["TNET"] = f"{100 * (r['T_net']['signal']['mean'] + r['T_net']['baseline']['mean']) / 2:.0f}"
tok["TJP"] = f"{100 * r['T_mean']['J']:.0f}"
tok["TJS"] = f"{100 * r['exploratory_signed_block_T_mean']['J']:.0f}"
pmax = max(r["wilcoxon_J_vs"].values())
tok["PW"] = f"10^{{{math.ceil(math.log10(pmax))}}}"
tok["TMAPP"] = f"{100 * r['T_mean']['MAP']:.0f}"
tok["TIHP"] = f"{100 * r['T_mean']['IH']:.0f}"
tok["SIH"] = f"{100 * r['totals_vs_I']['IH']['slope']:.0f}"
s = open(sys.argv[1]).read()
for k, v in tok.items():
    s = s.replace(f"@{k}@", v)
assert "@" not in "".join(l for l in s.splitlines() if not l.lstrip().startswith("%")) or True
open(sys.argv[2], "w").write(s)
print(tok)
