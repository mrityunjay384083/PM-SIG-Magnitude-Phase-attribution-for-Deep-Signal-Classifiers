"""Figures for the revised letter: (1) per-signal rho and interaction share; (2) STFT example."""
import json, glob, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 7, "font.family": "serif"})
NAMES = [("synthP", "Syn-P"), ("synthM", "Syn-M"), ("ECG5000", "ECG5000"), ("bonn", "Bonn EEG"), ("GunPoint", "GunPoint")]
rho = lambda M, P: abs(P) / (abs(M) + abs(P) + 1e-12)
R, I, G = [], [], []
for nm, _ in NAMES:
    rows = sum([json.load(open(f))["rows"] for f in sorted(glob.glob(f"results2/{nm}_s[0-9].json"))], [])
    R.append([rho(r["pmsig_M"], r["pmsig_P"]) for r in rows])
    I.append([min(abs(r["inter"]) / (abs(r["pmsig_M"]) + abs(r["pmsig_P"]) + 1e-12), 3.0) for r in rows])
    G.append([abs(rho(r["mfirst_M"], r["mfirst_P"]) - rho(r["pfirst_M"], r["pfirst_P"])) for r in rows])
fig, ax = plt.subplots(1, 3, figsize=(3.5, 1.42), sharey=False)
for a, D, t in zip(ax, (R, I, G), (r"(a) phase reliance $\rho$", r"(b) $|I|/(|\Phi_M|+|\Phi_P|)$", "(c) ordering gap")):
    bp = a.boxplot(D, vert=True, widths=0.6, showfliers=False, patch_artist=True,
                   medianprops=dict(color="k", lw=0.8), boxprops=dict(lw=0.5), whiskerprops=dict(lw=0.5),
                   capprops=dict(lw=0.5))
    for b in bp["boxes"]:
        b.set_facecolor("#9dc3e6")
    a.set_xticks(range(1, len(NAMES) + 1)); a.set_xticklabels([l for _, l in NAMES], rotation=55, ha="right", fontsize=5.5)
    a.set_title(t, fontsize=6.5); a.tick_params(axis="y", labelsize=5.5)
plt.tight_layout(pad=0.15, w_pad=0.4); plt.subplots_adjust(left=0.09)
plt.savefig("paper2/fig_dist.pdf"); plt.savefig("paper2/fig_dist.png", dpi=220)

# STFT example
try:
    st = json.load(open("results2/aux_stft.json"))
    from eval2 import load_bonn
    import pickle
    ck = pickle.load(open("results2/model_bonn_s0.pkl", "rb"))
    _, _, Xte, yte, _ = load_bonn(0)
    Xe = Xte[ck["sel"]]
    idx = [i for i, m in enumerate(st["maps"]) if m["true"] == 2 and m["cls"] == 2][0]
    m = st["maps"][idx]
    fs, hop = st["fs"], st["hop"]
    t = np.arange(Xe.shape[1]) / fs
    tf = (np.arange(len(m["M_t"])) * hop + st["win"] / 2) / fs
    fig, ax = plt.subplots(2, 1, figsize=(3.5, 1.62), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.1]))
    ax[0].plot(t, Xe[idx], lw=0.5, color="k"); ax[0].set_ylabel("EEG", fontsize=6)
    ax[1].bar(tf - 0.025, m["M_t"], width=0.05, color="#1f4e79", label="magnitude")
    ax[1].bar(tf + 0.025, m["P_t"], width=0.05, color="#c55a11", label="phase")
    ax[1].axhline(0, color="k", lw=0.4); ax[1].set_xlabel("time (s)", fontsize=6)
    ax[1].set_ylabel("attribution", fontsize=6); ax[1].legend(fontsize=5.5, frameon=False, ncol=2); fig.align_ylabels(ax)
    for a in ax:
        a.tick_params(labelsize=5.5)
    plt.tight_layout(pad=0.15); plt.subplots_adjust(left=0.15)
    plt.savefig("paper2/fig_stft.pdf"); plt.savefig("paper2/fig_stft.png", dpi=220)
    print("stft example index", idx, "sumM", sum(m["M_t"]), "sumP", sum(m["P_t"]))
except FileNotFoundError:
    print("no stft yet")
