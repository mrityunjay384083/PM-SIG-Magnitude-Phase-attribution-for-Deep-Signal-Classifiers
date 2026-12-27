"""Interaction matrices for the explained signals of one task and seed.

Usage: python run_interaction.py TASK SEED N_SIGNALS S R_J BETA [START]
(with START, signals START..N_SIGNALS-1 are written to ..._partSTART.npz; merge_parts() joins them)
TASK in {synthX, synthP, GunPoint}. For each explained signal (the stratified test subset
stored with the model checkpoint), the predicted-class logit is explained with
  * PM-SIG on the original ReLU network (R_J surrogates, 32-node rule): magnitude and phase
    maps, single-ordering maps, marginal interaction maps iota_M and iota_P, and I;
  * the interaction matrix J on the SoftPlus version of the network (same surrogates,
    S x S midpoint nodes), as proposed for Integrated Hessians.
Writes results2/interaction_TASK_sSEED.npz."""
import sys, time, pickle
import jax, jax.numpy as jnp, numpy as np
import model as M, model_fcn as F
from data import synth_task, synth_x, load_ucr
from pmsig2 import dft_pair, baseline_phases, pmsig
from interaction import CrossHessian, marginal_interaction

task, seed, nsig, S, RJ, BETA = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
start = int(sys.argv[7]) if len(sys.argv) > 7 else None
ck = pickle.load(open(f"results2/model_{task}_s{seed}.pkl", "rb"))
A_ref, sel = np.asarray(ck["A_ref"], np.float32), ck["sel"]
if task == "synthX":
    Xtr, ytr, _ = synth_x(2000, seed=100 + seed); Xte, yte, (hi, co) = synth_x(500, seed=900 + seed)
    sd = Xtr.std(); Xte = Xte / sd
    extra = dict(high=hi[sel], coherent=co[sel])
elif task == "synthP":
    Xte, yte = synth_task("P", 500, seed=900 + seed); extra = {}
else:
    _, _, Xte, yte, _ = load_ucr(task); extra = {}

if task in ("synthX", "synthP"):
    p = ck["params"]

    def logit(x, act):
        h = x[None, :]
        for W, b in p[:-1]:
            h = act(M._conv_circ(h, W, b))
        return h.mean(axis=1) @ p[-1][0] + p[-1][1]
else:
    pr, st = ck["params"], ck["state"]

    def logit(x, act):
        h = x[None, None, :]
        for q, s in zip(pr[:-1], st):
            h = F._conv(h, q["W"], q["b"])
            h = (h - s["mu"][None, :, None]) / jnp.sqrt(s["var"][None, :, None] + 1e-5)
            h = act(h * q["g"][None, :, None] + q["be"][None, :, None])
        return (h.mean(axis=2) @ pr[-1]["W"] + pr[-1]["b"])[0]

relu = jax.nn.relu
sp = lambda z: jax.nn.softplus(BETA * z) / BETA
N = Xte.shape[1]; K = N // 2 + 1
an, sy, fr = dft_pair(N)
CH = CrossHessian(lambda a, ph, c: logit(sy(a * jnp.exp(1j * ph)), sp)[c])
pm = jax.jit(lambda x, c, P: pmsig(lambda z: logit(z, relu)[c], x, jnp.asarray(A_ref), None, an, sy, fr,
                                   R=RJ, m=32, Phis_b=P))
lg = jax.jit(lambda x: (logit(x, relu), logit(x, sp)))

out = {k: [] for k in ("idx", "cls", "true", "logit_relu", "logit_sp", "J", "I_sp", "sumJ", "I_relu", "phiM", "phiP",
                       "fx", "fbase", "mag", "pha", "mag_M", "pha_M", "mag_P", "pha_P", "iotaM", "iotaP")}
t0 = time.time()
for n, i in enumerate(sel[(start or 0):nsig]):
    x = jnp.asarray(Xte[i], jnp.float32)
    C = an(x); A, Phi = jnp.abs(C), jnp.angle(C)
    lr, ls = lg(x); c = int(jnp.argmax(lr))
    P = baseline_phases(jax.random.PRNGKey(2000 + int(i)), Phi, fr, RJ)
    r = pm(x, c, P)
    iM, iP = marginal_interaction(r)
    J, Isp, sums = CH.matrix(A, A_ref, Phi, P, c, S=S)
    vals = dict(idx=int(i), cls=c, true=int(yte[i]), logit_relu=float(lr[c]), logit_sp=float(ls[c]), J=J.astype(np.float32),
                I_sp=Isp.mean(), sumJ=sums.mean(), I_relu=float(r["inter"]), phiM=float(r["phiM_exact"]), phiP=float(r["phiP_exact"]),
                fx=float(r["fx"]), fbase=float(r["fbase"]), mag=r["mag"], pha=r["pha"], mag_M=r["mag_Mfirst"], pha_M=r["pha_Mfirst"],
                mag_P=r["mag_Pfirst"], pha_P=r["pha_Pfirst"], iotaM=iM, iotaP=iP)
    for k, v in vals.items():
        out[k].append(np.asarray(v))
    if n % 10 == 0:
        print(f"{task} s{seed} signal {n}: I_relu {vals['I_relu']:.3f} I_sp {vals['I_sp']:.3f} sumJ {vals['sumJ']:.3f} t {time.time()-t0:.0f}s", flush=True)
if extra:
    extra = {k: v[(start or 0):nsig] for k, v in extra.items()}
suffix = "" if start is None else f"_part{start}"
np.savez_compressed(f"results2/interaction_{task}_s{seed}{suffix}.npz", S=S, RJ=RJ, beta=BETA,
                    **{k: np.stack(v) for k, v in out.items()}, **extra)
print("done", task, seed, round(time.time() - t0), "s")
