"""Summary statistics of the interaction matrices (results2/interaction_*.npz).
Usage: python aggregate_interaction.py  -> results2/interaction_summary.json"""
import json, os
import numpy as np


def stats(path, bands=None):
    d = np.load(path)
    J = d["J"].astype(np.float64)                      # (n, K, K)
    n, K, _ = J.shape
    aJ = np.abs(J); tot = aJ.sum(axis=(1, 2))
    dfx = np.abs(d["fx"] - d["fbase"])
    k = np.arange(K); dist = np.abs(k[:, None] - k[None, :])
    out = dict(n=int(n), S=int(d["S"]), RJ=int(d["RJ"]), beta=float(d["beta"]))
    # completeness of J (SoftPlus model) relative to the output change, and smoothing effects
    out["complete_err_med"] = float(np.median(np.abs(d["sumJ"] - d["I_sp"]) / dfx))
    out["logit_change_med"] = float(np.median(np.abs(d["logit_sp"] - d["logit_relu"]) / np.abs(d["logit_relu"])))
    out["I_change_med"] = float(np.median(np.abs(d["I_sp"] - d["I_relu"]) / dfx))
    out["corr_rows_iotaM_med"] = float(np.median([np.corrcoef(J[i].sum(1), d["iotaM"][i])[0, 1] for i in range(n)]))
    out["corr_cols_iotaP_med"] = float(np.median([np.corrcoef(J[i].sum(0), d["iotaP"][i])[0, 1] for i in range(n)]))
    share = np.abs(d["I_relu"]) / (np.abs(d["phiM"]) + np.abs(d["phiP"]))
    out["I_share_med"] = float(np.median(share))
    # coupling structure
    out["offdiag_share_med"] = float(np.median((aJ * (dist >= 2)).sum(axis=(1, 2)) / tot))
    if bands is not None:
        for name, (rows, cols) in bands.items():
            m = np.zeros((K, K), bool); m[np.ix_(rows, cols)] = True
            sh = (aJ * m).sum(axis=(1, 2)) / tot
            out[f"block_{name}_med"] = float(np.median(sh))
            out[f"block_{name}_q25"] = float(np.quantile(sh, 0.25)); out[f"block_{name}_q75"] = float(np.quantile(sh, 0.75))
            out[f"block_{name}_area"] = float(m.mean())
            if "coherent" in d:
                for v in (0, 1):
                    s = d["coherent"] == v
                    out[f"block_{name}_med_coh{v}"] = float(np.median(sh[s]))
    else:
        for L in (5, 10, 20):
            m = np.zeros((K, K), bool); m[:L, :L] = True
            out[f"low{L}_share_med"] = float(np.median((aJ * m).sum(axis=(1, 2)) / tot)); out[f"low{L}_area"] = float(m.mean())
    return out


def merge_parts(task, seed=0):
    """Join results2/interaction_TASK_sSEED_partN.npz files (in order of N) into one file."""
    import glob, re
    full = f"results2/interaction_{task}_s{seed}.npz"
    parts = sorted(glob.glob(f"results2/interaction_{task}_s{seed}_part*.npz"), key=lambda q: int(re.findall(r"part(\d+)", q)[0]))
    if not parts or os.path.exists(full):
        return
    ds = [dict(np.load(q)) for q in parts]
    keys = [k for k in ds[0] if k not in ("S", "RJ", "beta")]
    np.savez_compressed(full, S=ds[0]["S"], RJ=ds[0]["RJ"], beta=ds[0]["beta"], **{k: np.concatenate([d[k] for d in ds]) for k in keys})


for t in ("synthX", "synthP", "GunPoint", "bonn"):
    merge_parts(t)
res = {}
K = 129
B1 = np.arange(6, 26); B2 = np.arange(39, 65)
if os.path.exists("results2/interaction_synthX_s0.npz"):
    res["synthX"] = stats("results2/interaction_synthX_s0.npz",
                          bands={"B1B2": (B1, B2), "B1B1": (B1, B1), "B2B2": (B2, B2), "B2B1": (B2, B1),
                                 "B12B12": (np.concatenate([B1, B2]), np.concatenate([B1, B2]))})
for t in ("synthP", "GunPoint", "bonn"):
    p = f"results2/interaction_{t}_s0.npz"
    if os.path.exists(p):
        res[t] = stats(p)
json.dump(res, open("results2/interaction_summary.json", "w"), indent=1)
print(json.dumps(res, indent=1))
