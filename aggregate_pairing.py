"""Pre-specified metrics of the Syn-X2 pairing test (results2/synthX2_preregistration.md).
Usage: python aggregate_pairing.py  -> results2/pairing_summary.json"""
import json, glob, re
import numpy as np
from scipy.stats import wilcoxon

BANDS = dict(A=np.arange(7, 26), D=np.arange(27, 46), C=np.arange(47, 66), B=np.arange(67, 86))
A, B, C, D = (BANDS[k] for k in "ABCD")


def T_matrix(X):
    b = lambda R, Q: np.abs(X[:, R][:, :, Q]).sum(axis=(1, 2))
    t = b(A, C) + b(B, D); f = b(A, D) + b(B, C)
    return t / (t + f)


def T_outer(u, v):
    """Pairing score of the rank-one matrix |u| |v|^T (block sums factorize)."""
    su = lambda R: np.abs(u[:, R]).sum(1); sv = lambda Q: np.abs(v[:, Q]).sum(1)
    t = su(A) * sv(C) + su(B) * sv(D); f = su(A) * sv(D) + su(B) * sv(C)
    return t / (t + f)


def main():
    files = sorted(glob.glob("results2/pairing_synthX2_s*.npz"), key=lambda q: int(re.findall(r"_s(\d+)", q)[0]))
    per_seed, pooled = {}, {m: [] for m in ("J", "IH", "LOC", "MAP", "MARG")}
    tot = {m: ([], []) for m in ("J", "IH", "LOC")}
    tnet = {"signal": [], "baseline": []}
    groups, checks, conv = [], {}, []
    for fpath in files:
        s = int(re.findall(r"_s(\d+)", fpath)[0]); d = np.load(fpath)
        checks[s] = json.loads(str(d["check"]))
        Ts = dict(J=T_matrix(d["J"]), IH=T_matrix(d["IH"]), LOC=T_matrix(d["LOC"]),
                  MAP=T_outer(d["mag"], d["pha"]), MARG=T_outer(d["iotaM"], d["iotaP"]))
        per_seed[s] = {m: float(v.mean()) for m, v in Ts.items()}
        per_seed[s].update({f"{m}_frac_gt_half": float((v > 0.5).mean()) for m, v in Ts.items()})
        for m, v in Ts.items():
            pooled[m].append(v)
        I = d["I"]
        for m, S_ in (("J", d["sumJ"]), ("IH", d["IH"].sum(axis=(1, 2))), ("LOC", d["LOC"].sum(axis=(1, 2)))):
            tot[m][0].append(S_); tot[m][1].append(I)
        cor = np.abs(d["corner"])                                     # (n, context, R=(A,B), Q=(C,D))
        for ci, name in enumerate(("signal", "baseline")):
            tr = cor[:, ci, 0, 0] + cor[:, ci, 1, 1]; fa = cor[:, ci, 0, 1] + cor[:, ci, 1, 0]
            tnet[name].append(tr / (tr + fa))
        groups.append(np.stack([d["hA"], d["hB"]], 1))
        conv.extend([c for c in d["ih_conv"] if np.isfinite(c)])

    pooled = {m: np.concatenate(v) for m, v in pooled.items()}
    groups = np.concatenate(groups)
    res = dict(n_signals=int(len(pooled["J"])), seeds=sorted(per_seed), checks=checks, per_seed=per_seed)
    res["T_mean"] = {m: float(v.mean()) for m, v in pooled.items()}
    res["T_sd_over_seeds"] = {m: float(np.std([per_seed[s][m] for s in per_seed], ddof=1)) if len(per_seed) > 1 else None
                              for m in pooled}
    res["T_median"] = {m: float(np.median(v)) for m, v in pooled.items()}
    res["T_min"] = {m: float(v.min()) for m, v in pooled.items()}
    res["frac_T_gt_half"] = {m: float((v > 0.5).mean()) for m, v in pooled.items()}
    res["wilcoxon_J_vs"] = {m: float(wilcoxon(pooled["J"], pooled[m]).pvalue) for m in pooled if m != "J"}
    res["T_by_group"] = {f"hA{a}_hB{b}": {m: float(v[(groups[:, 0] == a) & (groups[:, 1] == b)].mean()) for m, v in pooled.items()}
                         for a in (0, 1) for b in (0, 1)}
    res["T_net"] = {k: dict(mean=float(np.concatenate(v).mean()), min=float(np.concatenate(v).min())) for k, v in tnet.items()}
    res["totals_vs_I"] = {}
    for m, (S_, I) in tot.items():
        S_, I = np.concatenate(S_), np.concatenate(I)
        res["totals_vs_I"][m] = dict(agg_rel_err=float(np.abs(S_ - I).sum() / np.abs(I).sum()),
                                     slope=float((S_ * I).sum() / (I * I).sum()), corr=float(np.corrcoef(S_, I)[0, 1]))
    # exploratory (not pre-specified): pairing score computed from signed block sums
    expl = {m: [] for m in ("J", "IH", "LOC")}
    for fpath in files:
        d = np.load(fpath)
        for m in expl:
            X = d[m]; b = lambda R, Q: np.abs(X[:, R][:, :, Q].sum(axis=(1, 2)))
            t = b(A, C) + b(B, D); f = b(A, D) + b(B, C); expl[m].append(t / (t + f))
    res["exploratory_signed_block_T_mean"] = {m: float(np.concatenate(v).mean()) for m, v in expl.items()}
    res["J_best_on_every_seed"] = bool(all(per_seed[s]["J"] > max(per_seed[s][m] for m in pooled if m != "J") for s in per_seed))
    res["bayes_agree_sp_mean"] = float(np.mean([checks[s]["bayes_agree_sp"] for s in checks]))
    res["acc_sp_mean"] = float(np.mean([checks[s]["acc_sp"] for s in checks]))
    res["ih_quadrature_64_vs_128_rel_diff_max"] = float(max(conv)) if conv else None
    json.dump(res, open("results2/pairing_summary.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
