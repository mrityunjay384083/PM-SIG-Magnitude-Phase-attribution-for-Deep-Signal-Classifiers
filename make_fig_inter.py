"""Fig. 1: PM-SIG maps and interaction matrices for one Syn-X signal and one GunPoint signal.

Signals are chosen by a fixed rule from the interaction runs (seed 0): Syn-X, among correctly
classified signals with a coherent B2 phase, the one whose (B1, B2) block share of |J| is
closest to the median over all explained signals; GunPoint, the one whose off-diagonal share
of |J| is closest to the median. The PM-SIG maps and J are recomputed for these signals with the same
R = 16 surrogates (J on the SoftPlus network: beta = 10 for the circular CNN, 50 for the FCN).
Usage: python make_fig_inter.py OUT.pdf"""
import sys, os, json, pickle
import jax, jax.numpy as jnp, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import model as M, model_fcn as F
from data import synth_x, load_ucr
from pmsig2 import dft_pair, pmsig, baseline_phases
from interaction import CrossHessian

OUT = sys.argv[1] if len(sys.argv) > 1 else "fig_inter.pdf"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7, "pdf.fonttype": 42,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2, "axes.labelpad": 1.5})
BLUE, ORANGE = "#257de0", "#f47230"
B1, B2 = (6, 26), (39, 65)


def share_block(J, r, c):
    a = np.abs(J); return a[r[0]:r[1], c[0]:c[1]].sum() / a.sum()


def offdiag(J):
    a = np.abs(J); k = np.arange(len(J)); return (a * (np.abs(k[:, None] - k[None, :]) >= 2)).sum() / a.sum()


# ---------------------------------------------------------------- choose the signals
dx = np.load("results2/interaction_synthX_s0.npz"); dg = np.load("results2/interaction_GunPoint_s0.npz")
bx = np.array([share_block(J, B1, B2) for J in dx["J"]])
ok = (dx["coherent"] == 1) & (dx["cls"] == dx["true"])
ix = np.where(ok)[0][np.argmin(np.abs(bx[ok] - np.median(bx)))]
og = np.array([offdiag(J) for J in dg["J"]])
okg = dg["cls"] == dg["true"]
ig = np.where(okg)[0][np.argmin(np.abs(og[okg] - np.median(og)))]

# ---------------------------------------------------------------- PM-SIG maps with R = 16
ckx = pickle.load(open("results2/model_synthX_s0.pkl", "rb")); px = ckx["params"]
Xtr, _, _ = synth_x(2000, seed=100); Xte, _, _ = synth_x(500, seed=900); Xte = Xte / Xtr.std()
ckg = pickle.load(open("results2/model_GunPoint_s0.pkl", "rb"))
_, _, Gte, _, _ = load_ucr("GunPoint")


def logit_x(x, act=jax.nn.relu):
    h = x[None, :]
    for W, b in px[:-1]:
        h = act(M._conv_circ(h, W, b))
    return h.mean(axis=1) @ px[-1][0] + px[-1][1]


pg, sg = ckg["params"], ckg["state"]


def logit_g(x, act=jax.nn.relu):
    h = x[None, None, :]
    for q, s in zip(pg[:-1], sg):
        h = F._conv(h, q["W"], q["b"])
        h = (h - s["mu"][None, :, None]) / jnp.sqrt(s["var"][None, :, None] + 1e-5)
        h = act(h * q["g"][None, :, None] + q["be"][None, :, None])
    return (h.mean(axis=2) @ pg[-1]["W"] + pg[-1]["b"])[0]


CACHE = "results2/fig_inter_cache.npz"
cache = dict(np.load(CACHE)) if os.path.exists(CACHE) else {}
cases = []
for name, X, idx, logit, ck, d, i, beta in (("Syn-X", Xte, dx["idx"][ix], logit_x, ckx, dx, ix, 10.0),
                                             ("GunPoint", Gte, dg["idx"][ig], logit_g, ckg, dg, ig, 50.0)):
    x = jnp.asarray(X[idx], jnp.float32); n = len(x); an, sy, fr = dft_pair(n)
    c = int(d["cls"][i]); A_ref = jnp.asarray(ck["A_ref"], jnp.float32)
    C = an(x); A, Phi = jnp.abs(C), jnp.angle(C)
    P = baseline_phases(jax.random.PRNGKey(5), Phi, fr, 16)
    r = pmsig(lambda z: logit(z)[c], x, A_ref, None, an, sy, fr, R=16, m=32, Phis_b=P)
    if f"{name}_J" in cache and int(cache[f"{name}_idx"]) == int(idx):
        J, Isp = cache[f"{name}_J"], cache[f"{name}_Isp"]
    else:
        sp = (lambda b: (lambda z: jax.nn.softplus(b * z) / b))(beta)
        CH = CrossHessian(lambda a, ph, cc, lg=logit, sy=sy, sp=sp: lg(sy(a * jnp.exp(1j * ph)), sp)[cc])
        J, Isp, sums = CH.matrix(A, A_ref, Phi, P, c, S=16)
        cache.update({f"{name}_J": J, f"{name}_Isp": Isp, f"{name}_idx": np.array(idx)})
        np.savez_compressed(CACHE, **cache)
    cases.append(dict(name=name, idx=int(idx), m=np.asarray(r["mag"]), p=np.asarray(r["pha"]), J=J,
                      PhiM=float(np.sum(r["mag"])), PhiP=float(np.sum(r["pha"])), I=float(r["inter"]),
                      sumJ=float(J.sum()), I_sp=float(Isp.mean()), block=float(share_block(J, B1, B2)), offdiag=float(offdiag(J)),
                      fx_minus_fbase=float(r["fx"] - r["fbase"])))

# ---------------------------------------------------------------- plot
fig = plt.figure(figsize=(3.5, float(os.environ.get("FIG_H", "2.8"))))
gs = fig.add_gridspec(2, 2, height_ratios=[0.62, 1.0], hspace=0.42, wspace=0.34, left=0.10, right=0.985, top=0.95, bottom=0.17)
lims = [81, 21]
for j, c in enumerate(cases):
    L = lims[j]; k = np.arange(L)
    ax = fig.add_subplot(gs[0, j])
    ax.axhline(0, color="0.6", lw=0.4)
    ax.plot(k, c["m"][:L], color=BLUE, lw=0.9, label=r"magnitude $\bar m_k$")
    ax.plot(k, c["p"][:L], color=ORANGE, lw=0.9, label=r"phase $\bar p_k$")
    if j == 0:
        for (a, b) in (B1, B2):
            ax.axvspan(a - 0.5, b - 0.5, color="0.92", lw=0, zorder=0)
        ax.text((B1[0] + B1[1]) / 2, 1.0, r"$B_1$", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.5)
        ax.text((B2[0] + B2[1]) / 2, 1.0, r"$B_2$", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.5)
    ax.set_xlim(-0.5, L - 0.5); ax.set_title(f"({'ab'[j]}) {c['name']}", fontsize=7, pad=2)
    ax.set_xlabel("frequency bin", fontsize=6.5); ax.tick_params(labelsize=6)
    if j == 0:
        ax.set_ylabel("attribution", fontsize=6.5)
    ax = fig.add_subplot(gs[1, j])
    Jn = c["J"][:L, :L] / np.abs(c["J"]).max()
    Jt = np.sign(Jn) * np.sqrt(np.abs(Jn))                     # square-root colour scale
    im = ax.imshow(Jt, origin="lower", cmap="RdBu_r", norm=TwoSlopeNorm(0.0, -1.0, 1.0), interpolation="nearest",
                   extent=(-0.5, L - 0.5, -0.5, L - 0.5))
    if j == 0:
        for (r0, r1), (c0, c1) in ((B1, B2),):
            ax.add_patch(plt.Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0, r1 - r0, fill=False, lw=0.6, ls="--", color="0.2"))
        ax.text(B2[1] + 1, (B1[0] + B1[1]) / 2, r"$(B_1,B_2)$", fontsize=6, va="center")
    ax.set_title(f"({'cd'[j]}) interaction matrix, {c['name']}", fontsize=7, pad=2)
    ax.set_xlabel(r"phase bin $l$", fontsize=6.5); ax.set_ylabel(r"magnitude bin $k$", fontsize=6.5)
    ax.tick_params(labelsize=6)
h, l = fig.axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower left", ncol=2, frameon=False, fontsize=6.5, bbox_to_anchor=(0.04, 0.0), handlelength=1.4, columnspacing=1.0)
cax = fig.add_axes([0.60, 0.04, 0.37, 0.018])
tv = np.array([-1, -0.25, 0, 0.25, 1])
cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=np.sign(tv) * np.sqrt(np.abs(tv)))
cb.ax.set_xticklabels(["$-1$", "$-0.25$", "0", "0.25", "1"])
cb.ax.tick_params(labelsize=5.5, length=1.5, pad=1); cb.outline.set_linewidth(0.4)
fig.savefig(OUT); fig.savefig(OUT.replace(".pdf", ".png"), dpi=300)
json.dump([{k: v for k, v in c.items() if k not in ("m", "p", "J")} for c in cases], open(OUT.replace(".pdf", ".json"), "w"), indent=1)
print(json.dumps([{k: v for k, v in c.items() if k not in ("m", "p", "J")} for c in cases], indent=1))
