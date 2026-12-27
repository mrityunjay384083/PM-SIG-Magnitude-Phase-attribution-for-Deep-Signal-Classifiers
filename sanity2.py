"""Extended sanity checks (Adebayo et al., NeurIPS 2018) for all magnitude/phase attribution methods.

Usage: python sanity2.py TASK SEED N_SIG [datarand]
  TASK in {ECG5000, bonn, GunPoint}; uses the trained FCN saved by run2.py.

Model randomization: cascading re-initialization of the FCN from the output layer
(dense -> conv3 -> conv2 -> conv1) with fresh random weights and affine parameters
(batch-normalization running statistics are kept). Data randomization (optional): an
FCN with identical hyperparameters trained on permuted training labels.

For every level, the same surrogate draws are used, so differences are due to the model only.
Methods: PM-SIG, M-first, P-first, CDIG-polar, polar G x I, polar gradient (no
input-difference factor), and time-domain integrated gradients (IG).
A model-free proxy (input-baseline difference scaled by magnitude) quantifies how much of a
ranking is determined without the model.
"""
import sys, os, json, pickle, time
import jax, jax.numpy as jnp, numpy as np
from scipy.stats import spearmanr
import model_fcn as F
from pmsig2 import pmsig, cdig_polar, dft_pair, baseline_phases, wrap
from eval2 import load_bonn
from data import load_ucr

task, seed, NSIG = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
DATARAND = len(sys.argv) > 4 and sys.argv[4] == "datarand"
R, M_NODES, M_CDIG, CHUNK = 16, 32, 128, 4
t0 = time.time()

# ------------------------------------------------------------------ data and trained model
ck = pickle.load(open(f"results2/model_{task}_s{seed}.pkl", "rb"))
if task == "bonn":
    Xtr, ytr, Xte, yte, nc = load_bonn(seed)
    cw = len(ytr) / (nc * np.bincount(ytr)); epochs, bs = 40, 32
elif task == "ECG5000":
    d = [np.loadtxt(os.path.join(os.environ.get("ECG5000_DIR", "data/ecg5000"), f"ECG5000_{p}.tsv"))
         for p in ("TRAIN", "TEST")]
    Xtr, ytr = d[0][:, 1:].astype(np.float32), d[0][:, 0].astype(int) - 1
    Xte, yte = d[1][:, 1:].astype(np.float32), d[1][:, 0].astype(int) - 1
    nc, cw, epochs, bs = 5, None, 300, 32
else:
    Xtr, ytr, Xte, yte, nc = load_ucr(task)
    cw, epochs, bs = None, 300, 16
params, state, A_ref = ck["params"], ck["state"], ck["A_ref"]
sel = np.asarray(ck["sel"])[::2][:NSIG]            # every other explained signal: all classes covered
Xe = Xte[sel]
cls = F.predict(params, state, Xe).argmax(1)
n = Xe.shape[1]
an, sy, fr = dft_pair(n)
frn = np.asarray(fr) > 0
A_ref_j = jnp.asarray(A_ref)


def logit(p, s, x, c):
    return F.forward_batch(p, s, x[None, :], False)[0][0][c]


@jax.jit
def core(p, s, x, c, Pb):
    f = lambda z: logit(p, s, z, c)
    r = pmsig(f, x, A_ref_j, None, an, sy, fr, R=R, m=M_NODES, Phis_b=Pb)
    C = an(x); A, Phi = jnp.abs(C), jnp.angle(C)
    g = lambda a, ph: f(sy(a * jnp.exp(1j * ph)))
    gA, gP = jax.grad(g, argnums=(0, 1))(A, Phi)
    ts = (jnp.arange(M_NODES) + 0.5) / M_NODES
    df = jax.grad(f)

    def tig(Pbr):
        xb = sy(A_ref_j * jnp.exp(1j * Pbr))
        gr = jax.vmap(lambda t: df(xb + t * (x - xb)))(ts).mean(0)
        return gr * (x - xb), jnp.abs(x - xb)
    ti, tprox = jax.vmap(tig)(Pb)
    return dict(pm_M=r["mag"], pm_P=r["pha"], mf_M=r["mag_Mfirst"], mf_P=r["pha_Mfirst"],
                pf_M=r["mag_Pfirst"], pf_P=r["pha_Pfirst"], gxi_M=r["gxi_mag"], gxi_P=r["gxi_pha"],
                grad_M=gA, grad_P=gP, tig=ti.mean(0), tprox=tprox.mean(0), A=A, Phi=Phi)


@jax.jit
def cd_chunk(p, s, x, c, P):
    return cdig_polar(lambda z: logit(p, s, z, c), x, A_ref_j, P, an, sy, m=M_CDIG)


def explain(p, s, x, c, Pb):
    o = {k: np.asarray(v) for k, v in core(p, s, x, c, Pb).items()}
    parts = [cd_chunk(p, s, x, c, Pb[i:i + CHUNK]) for i in range(0, R, CHUNK)]
    o["cd_M"] = np.asarray(sum(q["mag"] for q in parts) / len(parts))
    o["cd_P"] = np.asarray(sum(q["pha"] for q in parts) / len(parts))
    return o


POLAR = ["pm", "mf", "pf", "cd", "gxi", "grad"]


def vec(o, k, absval):
    if k == "tig":
        v = o["tig"]
    else:
        v = np.concatenate([o[f"{k}_M"], o[f"{k}_P"][frn]])
    return np.abs(v) if absval else v


def rho_of(o, k):
    M, P = o[f"{k}_M"].sum(), o[f"{k}_P"].sum()
    return float(abs(P) / (abs(M) + abs(P) + 1e-12))


# ------------------------------------------------------------------ models to compare
p_rand, _ = F.init(jax.random.PRNGKey(777 + seed), nc)
levels = {"trained": []}
for lab, layers in (("dense", [3]), ("conv3", [3, 2]), ("conv2", [3, 2, 1]), ("all", [3, 2, 1, 0])):
    levels[lab] = layers
models = {}
for lab, layers in levels.items():
    pp = [dict(q) for q in params]
    for L in layers:
        pp[L] = p_rand[L]
    models[lab] = (pp, state)
info = {}
if DATARAND:
    yperm = np.random.default_rng(4242 + seed).permutation(ytr)
    pr, sr = F.train(jax.random.PRNGKey(seed), Xtr, yperm, nc, epochs=epochs, bs=bs, class_weight=cw)
    models["datarand"] = (pr, sr)
    info["datarand_train_acc_on_permuted"] = F.accuracy(pr, sr, Xtr, yperm)
    info["datarand_test_acc"] = F.accuracy(pr, sr, Xte, yte)
    print("data-randomized model: train acc (permuted labels)", info["datarand_train_acc_on_permuted"],
          "test acc", info["datarand_test_acc"], flush=True)

# ------------------------------------------------------------------ explain
res = {lab: [] for lab in models}
proxy_rows = []
for i in range(len(Xe)):
    x = jnp.asarray(Xe[i]); c = int(cls[i])
    Pb = baseline_phases(jax.random.PRNGKey(5000 + 97 * seed + i), jnp.angle(an(x)), fr, R, True)
    outs = {lab: explain(pp, ss, x, c, Pb) for lab, (pp, ss) in models.items()}
    base = outs["trained"]
    # model-free proxies
    Pbn = np.asarray(Pb); A = base["A"]; Phi = base["Phi"]
    dphi = np.abs(np.asarray(wrap(jnp.asarray(Phi[None] - Pbn)))).mean(0)
    prox_polar = np.concatenate([np.abs(A - A_ref), (dphi * 0.5 * (A + A_ref))[frn]])
    prow = {k: float(spearmanr(vec(base, k, True), prox_polar).statistic) for k in POLAR}
    prow["tig"] = float(spearmanr(vec(base, "tig", True), base["tprox"]).statistic)
    proxy_rows.append(prow)
    for lab, o in outs.items():
        row = {}
        for k in POLAR + ["tig"]:
            row[f"abs_{k}"] = float(spearmanr(vec(base, k, True), vec(o, k, True)).statistic)
            row[f"sgn_{k}"] = float(spearmanr(vec(base, k, False), vec(o, k, False)).statistic)
        for k in POLAR[:-1]:
            row[f"rho_{k}"] = rho_of(o, k)
        row["rho_grad"] = rho_of(o, "grad")
        res[lab].append(row)
    if i % 5 == 0:
        print(task, seed, i, round(time.time() - t0), flush=True)

out = dict(task=task, seed=seed, n_signals=len(Xe), R=R, levels=list(models), info=info,
           proxy=proxy_rows, rows=res, time_s=time.time() - t0)
json.dump(out, open(f"results2/sanity2_{task}_s{seed}.json", "w"))
print("done", task, seed, round(time.time() - t0), flush=True)
