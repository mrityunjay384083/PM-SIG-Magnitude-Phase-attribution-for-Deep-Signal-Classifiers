"""Fig. 1 (v12): interaction matrices for Syn-X, GunPoint and Syn-X2, and the product of the
PM-SIG maps for the same Syn-X2 signal.

Signals are chosen by fixed rules: Syn-X and GunPoint as in make_fig_inter.py (same cached
R = 16 matrices); Syn-X2, the seed-0 signal whose pairing score of J (R = 4 run) is closest to
the median over all explained Syn-X2 signals. For that signal, J (SoftPlus network, beta = 10)
and the PM-SIG maps are recomputed with R = 16 surrogates.
Usage: python make_fig_inter2.py OUT.pdf"""
import sys, os, json, pickle, glob
import jax, jax.numpy as jnp, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import model as M
from data import synth_x2
from pmsig2 import dft_pair, pmsig, baseline_phases
from interaction import CrossHessian
from aggregate_pairing import T_matrix, T_outer, BANDS

OUT = sys.argv[1] if len(sys.argv) > 1 else "fig_inter.pdf"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7, "pdf.fonttype": 42,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2, "axes.labelpad": 1.5})
B1, B2 = (6, 26), (39, 65)
cache = dict(np.load("results2/fig_inter_cache.npz"))

# ---------------------------------------------------------------- Syn-X2 signal (fixed rule)
allT = np.concatenate([T_matrix(np.load(q)["J"]) for q in sorted(glob.glob("results2/pairing_synthX2_s*.npz"))])
d0 = np.load("results2/pairing_synthX2_s0.npz"); T0 = T_matrix(d0["J"])
j0 = int(np.argmin(np.abs(T0 - np.median(allT)))); idx = int(d0["idx"][j0]); c = int(d0["cls"][j0])
CK = "results2/fig_inter2_cache.npz"
if os.path.exists(CK) and int(np.load(CK)["idx"]) == idx:
    z = np.load(CK); J2, m2, p2 = z["J"], z["m"], z["p"]
else:
    ck = pickle.load(open("results2/model_synthX2_s0.pkl", "rb")); p = ck["params"]
    Xtr, _, _ = synth_x2(4000, seed=100); Xte, _, _ = synth_x2(1000, seed=900); Xte = Xte / Xtr.std()
    sp = lambda u: jax.nn.softplus(10.0 * u) / 10.0

    def logit(x, act):
        h = x[None, :]
        for W, b in p[:-1]:
            h = act(M._conv_circ(h, W, b))
        return h.mean(axis=1) @ p[-1][0] + p[-1][1]

    lo = lambda x, cc: (lambda q: q[cc] - q[1 - cc])(logit(x, sp))
    x = jnp.asarray(Xte[idx]); an, sy, fr = dft_pair(len(x)); A_ref = jnp.asarray(ck["A_ref"])
    C = an(x); A, Phi = jnp.abs(C), jnp.angle(C)
    P = baseline_phases(jax.random.PRNGKey(5), Phi, fr, 16)
    r = pmsig(lambda zz: lo(zz, c), x, A_ref, None, an, sy, fr, R=16, m=32, Phis_b=P)
    CH = CrossHessian(lambda a, ph, cc: lo(sy(a * jnp.exp(1j * ph)), cc))
    J2, _, _ = CH.matrix(A, A_ref, Phi, P, c, S=16)
    m2, p2 = np.asarray(r["mag"]), np.asarray(r["pha"])
    np.savez_compressed(CK, idx=idx, J=J2, m=m2, p=p2)
MP = np.abs(m2)[:, None] * np.abs(p2)[None, :]
info = dict(synthX2_idx=idx, hA=int(d0["hA"][j0]), hB=int(d0["hB"][j0]), T_J_R16=float(T_matrix(J2[None])[0]),
            T_maps_R16=float(T_outer(m2[None], p2[None])[0]), T_J_R4=float(T0[j0]), median_T_J=float(np.median(allT)))

# ---------------------------------------------------------------- plot
fig = plt.figure(figsize=(3.5, float(os.environ.get("FIG_H", "1.42"))))
gs = fig.add_gridspec(1, 3, wspace=0.16, left=0.085, right=0.995, top=0.89, bottom=0.215)
panels = [("(a) $\\mathbf{J}$, Syn-X2", J2, 96, "x2"),
          ("(b) $|\\bar{\\mathbf{m}}||\\bar{\\mathbf{p}}|^{\\mathsf{T}}$, Syn-X2", MP, 96, "x2"),
          ("(c) $\\mathbf{J}$, GunPoint", cache["GunPoint_J"], 21, None)]
box = lambda ax, r, cl, ls: ax.add_patch(plt.Rectangle((cl[0] - 0.5, r[0] - 0.5), cl[-1] - cl[0] + 1, r[-1] - r[0] + 1,
                                                        fill=False, lw=0.55, ls=ls, color="0.15"))
for j, (title, X, L, kind) in enumerate(panels):
    ax = fig.add_subplot(gs[0, j])
    Xn = X[:L, :L] / np.abs(X).max()
    im = ax.imshow(np.sign(Xn) * np.sqrt(np.abs(Xn)), origin="lower", cmap="RdBu_r", norm=TwoSlopeNorm(0.0, -1.0, 1.0),
                   interpolation="nearest", extent=(-0.5, L - 0.5, -0.5, L - 0.5), aspect="auto")
    if kind == "x2":
        Bd = BANDS
        for R_, Q_, ls in (("A", "C", "--"), ("B", "D", "--"), ("A", "D", ":"), ("B", "C", ":")):
            box(ax, Bd[R_], Bd[Q_], ls)
            yl = Bd[R_][-1] + 5.5 if R_ == "B" else Bd[R_][0] - 4.0
            ax.text(Bd[Q_].mean(), yl, R_ + Q_, fontsize=5, ha="center", va="center", color="0.1")
        ax.set_xticks([0, 40, 80]); ax.set_yticks([0, 40, 80])
    else:
        ax.set_xticks([0, 10, 20]); ax.set_yticks([0, 10, 20])
    ax.set_title(title, fontsize=6.5, pad=2)
    ax.set_xlabel(r"phase bin $l$", fontsize=6)
    if j == 0:
        ax.set_ylabel(r"magnitude bin $k$", fontsize=6)
    ax.tick_params(labelsize=5.5, pad=1)
fig.savefig(OUT); fig.savefig(OUT.replace(".pdf", ".png"), dpi=300)
json.dump(info, open(OUT.replace(".pdf", ".json"), "w"), indent=1)
print(json.dumps(info, indent=1))
