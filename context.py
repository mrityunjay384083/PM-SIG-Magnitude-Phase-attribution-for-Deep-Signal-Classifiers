"""Context-robustness test. Usage: python context.py TASK SEED

Each single-ordering attribution measures a component's effect in one fixed context:
  M-first: phase share v(MP)-v(M)  -> phase effect at the signal's OWN magnitude;
           magnitude share v(M)-v(0) -> magnitude effect at a SURROGATE phase.
  P-first: phase share v(P)-v(0)   -> phase effect at the REFERENCE magnitude A';
           magnitude share v(MP)-v(P) -> magnitude effect at the signal's OWN phase.
PM-SIG averages both contexts for each component. Here we measure, for every explained signal,
the sensitivity of the logit to smooth phase-only and magnitude-only distortions in all four
combinations of contexts, using the same distortion draws in every context:
  SP_own : phase distortion of S(A e^{j phi})          (own magnitude)
  SP_ref : phase distortion of S(A' e^{j phi})         (reference magnitude)
  SM_own : magnitude distortion of S(A e^{j phi})      (own phase)
  SM_sur : magnitude distortion of S(A e^{j phi'_r})   (surrogate phase, 4 draws)
and the four phase-share references e_ab = SP_a / (SP_a + SM_b).
"""
import sys, os, json, pickle, time
import jax, jax.numpy as jnp, numpy as np
from data import synth_task, load_ucr
from eval2 import load_bonn, SIGMA_P, SIGMA_M

task, seed = sys.argv[1], int(sys.argv[2])
N_DRAW, J, R_SUR = 8, 8, 4
t0 = time.time()
ck = pickle.load(open(f"results2/model_{task}_s{seed}.pkl", "rb"))
rows = json.load(open(f"results2/{task}_s{seed}.json"))["rows"]
if task in ("synthP", "synthM"):
    import model as M
    Xte, yte = synth_task(task[-1], 500, seed=900 + seed)
    params = ck["params"]
    fb = jax.jit(lambda X: M.batched(params, X))
    logits_batch = lambda X: np.asarray(fb(jnp.asarray(X, jnp.float32)))
else:
    import model_fcn as F
    if task == "bonn":
        _, _, Xte, yte, _ = load_bonn(seed)
    elif task == "ECG5000":
        d = np.loadtxt(os.path.join(os.environ.get("ECG5000_DIR", "data/ecg5000"), "ECG5000_TEST.tsv"))
        Xte, yte = d[:, 1:].astype(np.float32), d[:, 0].astype(int) - 1
    else:
        _, _, Xte, yte, _ = load_ucr(task)
    p, s = ck["params"], ck["state"]
    logits_batch = lambda X: F.predict(p, s, np.asarray(X, np.float32))
sel = np.asarray(ck["sel"]); Xe = Xte[sel]
cls = logits_batch(Xe).argmax(1)
A_ref = np.asarray(ck["A_ref"])
n = Xe.shape[1]; K = n // 2 + 1
free = np.ones(K, bool); free[0] = False
if n % 2 == 0:
    free[-1] = False
k = np.arange(K)
rng = np.random.default_rng(777 + seed)


def smooth(sig):
    c = rng.normal(0, 1, J) / np.sqrt(J); ps = rng.uniform(0, 2 * np.pi, J)
    return sig * sum(c[i] * np.cos(np.pi * (i + 1) * k / (K - 1) + ps[i]) for i in range(J))


def synth(Amag, Ph):
    return np.fft.irfft(Amag * np.exp(1j * Ph), n=n)


def energy_norm(Amag_new, Amag_old):
    return Amag_new * np.sqrt((Amag_old ** 2).sum() / ((Amag_new ** 2).sum() + 1e-12))


out = []
for i in range(len(Xe)):
    x = Xe[i]; c = int(cls[i])
    X = np.fft.rfft(x); A, Ph = np.abs(X), np.angle(X)
    phase_draws = [smooth(SIGMA_P) for _ in range(N_DRAW)]
    for sd in phase_draws:
        sd -= sd[0]; sd[~free] = 0.0
    mag_draws = [smooth(SIGMA_M) for _ in range(N_DRAW)]
    sur = [np.where(free, rng.uniform(-np.pi, np.pi, K), Ph) for _ in range(R_SUR)]
    batch, tags = [], []
    # base points
    batch += [x, synth(A_ref, Ph)] + [synth(A, P_) for P_ in sur]; tags += ["x", "ref"] + [f"sur{r}" for r in range(R_SUR)]
    for j, sd in enumerate(phase_draws):
        batch += [synth(A, Ph + sd), synth(A_ref, Ph + sd)]; tags += [f"po{j}", f"pr{j}"]
    for j, md in enumerate(mag_draws):
        Am = energy_norm(A * np.exp(md), A)
        batch.append(synth(Am, Ph)); tags.append(f"mo{j}")
        for r, P_ in enumerate(sur):
            batch.append(synth(Am, P_)); tags.append(f"ms{j}_{r}")
    L = logits_batch(np.array(batch, np.float32))[:, c]
    v = dict(zip(tags, L))
    SP_own = np.mean([abs(v[f"po{j}"] - v["x"]) for j in range(N_DRAW)])
    SP_ref = np.mean([abs(v[f"pr{j}"] - v["ref"]) for j in range(N_DRAW)])
    SM_own = np.mean([abs(v[f"mo{j}"] - v["x"]) for j in range(N_DRAW)])
    SM_sur = np.mean([abs(v[f"ms{j}_{r}"] - v[f"sur{r}"]) for j in range(N_DRAW) for r in range(R_SUR)])
    out.append(dict(SP_own=float(SP_own), SP_ref=float(SP_ref), SM_own=float(SM_own), SM_sur=float(SM_sur)))
json.dump(dict(task=task, seed=seed, rows=out, time_s=time.time() - t0),
          open(f"results2/context_{task}_s{seed}.json", "w"))
print("done", task, seed, round(time.time() - t0, 1), flush=True)
