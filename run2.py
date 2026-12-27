"""Revised experiments. Usage: python run2.py NAME SEED N_EVAL"""
import sys, json, time, os
import jax, jax.numpy as jnp, numpy as np
from pmsig2 import dft_pair
from eval2 import make_run, explain_set, load_bonn
from data import synth_task, synth_x, load_ucr

name, seed, N_EVAL = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
t0 = time.time()
if name in ("synthP", "synthM", "synthX"):
    import model as M
    if name == "synthX":
        # cross-band XOR task; one global scale (training standard deviation) for all signals
        Xtr, ytr, _ = synth_x(2000, seed=100 + seed); Xte, yte, _ = synth_x(500, seed=900 + seed)
        sd = Xtr.std(); Xtr, Xte = Xtr / sd, Xte / sd
    else:
        Xtr, ytr = synth_task(name[-1], 2000, seed=100 + seed); Xte, yte = synth_task(name[-1], 500, seed=900 + seed)
    ncls = 2
    params = M.train(jax.random.PRNGKey(seed), Xtr, ytr, ncls, epochs=60, bs=64)
    logits_fn = lambda x: M.logits(params, x)
    lb = jax.jit(lambda X: M.batched(params, X))
    logits_batch = lambda X: np.asarray(lb(jnp.asarray(X, jnp.float32)))
    arch = "circular-CNN"
else:
    import model_fcn as F
    if name == "ECG5000":
        d = [np.loadtxt(os.path.join(os.environ.get("ECG5000_DIR", "data/ecg5000"), f"ECG5000_{p}.tsv")) for p in ("TRAIN", "TEST")]
        Xtr, ytr = d[0][:, 1:].astype(np.float32), d[0][:, 0].astype(int) - 1
        Xte, yte = d[1][:, 1:].astype(np.float32), d[1][:, 0].astype(int) - 1
        ncls = 5; cw = None; epochs, bs = 300, 32
    elif name == "bonn":
        Xtr, ytr, Xte, yte, ncls = load_bonn(seed)
        cw = len(ytr) / (ncls * np.bincount(ytr)); epochs, bs = 40, 32
    else:
        Xtr, ytr, Xte, yte, ncls = load_ucr(name)
        cw = None; epochs, bs = (300, 16)
    params, state = F.train(jax.random.PRNGKey(seed), Xtr, ytr, ncls, epochs=epochs, bs=bs, class_weight=cw)
    logits_fn = F.make_logits(params, state)
    logits_batch = lambda X: F.predict(params, state, np.asarray(X, np.float32))
    arch = "FCN"
pred_te = logits_batch(Xte).argmax(1)
acc = float((pred_te == yte).mean())
# balanced accuracy (Bonn is imbalanced)
bacc = float(np.mean([(pred_te[yte == c] == c).mean() for c in np.unique(yte)]))
n = Xtr.shape[1]
an, sy, fr = dft_pair(n)
A_ref = np.abs(np.fft.rfft(Xtr, axis=1)).mean(0)
# dataset-level interventions (as in the first version)
rng = np.random.default_rng(seed)
Z = np.fft.rfft(Xte, axis=1); A, Ph = np.abs(Z), np.angle(Z); frn = np.asarray(fr)
U = rng.uniform(-np.pi, np.pi, Ph.shape); Phs = frn * U + (1 - frn) * Ph
acc_ps = float((logits_batch(np.fft.irfft(A * np.exp(1j * Phs), n=n)).argmax(1) == yte).mean())
acc_mr = float((logits_batch(np.fft.irfft(A_ref[None] * np.exp(1j * Ph), n=n)).argmax(1) == yte).mean())
# explained subset: stratified by true class, fixed by seed
rs = np.random.default_rng(1234 + seed)
per = int(np.ceil(N_EVAL / ncls))
sel = np.concatenate([rs.permutation(np.where(yte == c)[0])[:per] for c in range(ncls)])[:N_EVAL]
Xe = Xte[sel]; ce = pred_te[sel]
run = make_run(logits_fn, A_ref, an, sy, fr)
rows = explain_set(run, logits_batch, Xe, ce, jax.random.PRNGKey(1000 + seed), np.random.default_rng(5000 + seed))
for r, t in zip(rows, yte[sel]):
    r["true"] = int(t)
out = dict(name=name, seed=seed, arch=arch, n=n, n_train=len(Xtr), n_test=len(Xte), ncls=ncls,
           acc=acc, bacc=bacc, acc_ps=acc_ps, acc_mr=acc_mr, rows=rows, time_s=time.time() - t0)
json.dump(out, open(f"results2/{name}_s{seed}.json", "w"))
import pickle
if True:
    pickle.dump(dict(params=jax.device_get(params), state=jax.device_get(state) if arch == "FCN" else None,
                     A_ref=A_ref, sel=sel),
                open(f"results2/model_{name}_s{seed}.pkl", "wb"))
print(name, seed, arch, "acc", round(acc, 3), "bacc", round(bacc, 3), "ps", acc_ps, "mr", acc_mr, "t", round(time.time() - t0))
