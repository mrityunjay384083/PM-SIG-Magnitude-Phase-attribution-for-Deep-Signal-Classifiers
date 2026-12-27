"""Numerical verification of P1 (completeness), P2 (dummy) and P3 (shift invariance), float64."""
import json
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, numpy as np
from pmsig import pmsig, fixed_phase_mask, time_ig
from data import synth_task, load_ucr
from model import train, logits

out = {}
# P1/P2 values were computed by the earlier run of this script (see results/props_p12.txt)
out = {}
# ---------- P3: circular-shift invariance on a trained (circular, GAP) CNN ----------
Xtr, ytr, Xte, yte, ncls = load_ucr("GunPoint")
Xtr = Xtr.astype(np.float64); Xte = Xte.astype(np.float64)
params = train(jax.random.PRNGKey(0), Xtr, ytr, ncls, epochs=500, bs=16)
params = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), params)
n = Xtr.shape[1]; K = n // 2 + 1
A_ref = jnp.asarray(np.abs(np.fft.rfft(Xtr, axis=1)).mean(0))
kk = jnp.arange(K)
mskn = fixed_phase_mask(n)
rng = np.random.default_rng(0)
res = {"independent": {}, "paired": [], "timeIG_index_rel": []}
for R in (4, 16, 64):
    res["independent"][R] = []
c_of = jax.jit(lambda x: jnp.argmax(logits(params, x)))
PM = {}
def pm_fn(R, paired=False):
    def fn(x, c, key, Pb):
        f = lambda xx: logits(params, xx)[c]
        return pmsig(f, x, A_ref, key, R=R, m=32, Phis_b=Pb if paired else None)
    return jax.jit(fn)
for R in (4, 16, 64):
    PM[R] = pm_fn(R)
PMp = pm_fn(16, True)
TI = jax.jit(lambda x, c, Pb: time_ig(lambda xx: logits(params, xx)[c], x, A_ref, Pb)["attr"])
dummyPb = {R: jnp.zeros((R, K)) for R in (4, 16, 64)}
import time
t0=time.time()
for i in range(20):
    x = jnp.asarray(Xte[i]); tau = int(rng.integers(1, n))
    xs = jnp.roll(x, tau)
    c = int(c_of(x))
    for R in (4, 16, 64):
        r1 = PM[R](x, c, jax.random.PRNGKey(10 * i + 1), dummyPb[R])
        r2 = PM[R](xs, c, jax.random.PRNGKey(10 * i + 2), dummyPb[R])
        v1 = jnp.concatenate([r1["mag"], r1["pha"]]); v2 = jnp.concatenate([r2["mag"], r2["pha"]])
        res["independent"][R].append(float(jnp.linalg.norm(v1 - v2) / jnp.linalg.norm(v1)))
    r1 = PM[16](x, c, jax.random.PRNGKey(10 * i + 1), dummyPb[16])
    Pb2 = r1["Phis_b"] - mskn * (2 * np.pi * kk * tau / n)
    Phs = jnp.angle(jnp.fft.rfft(xs))
    Pb2 = mskn * Pb2 + (1 - mskn) * Phs
    r2 = PMp(xs, c, jax.random.PRNGKey(0), Pb2)
    v1 = jnp.concatenate([r1["mag"], r1["pha"]]); v2 = jnp.concatenate([r2["mag"], r2["pha"]])
    res["paired"].append(float(jnp.linalg.norm(v1 - v2) / jnp.linalg.norm(v1)))
    t1 = TI(x, c, r1["Phis_b"]); t2 = TI(xs, c, Pb2)
    res["timeIG_index_rel"].append(float(jnp.linalg.norm(t1 - t2) / jnp.linalg.norm(t1)))
    print(i, round(time.time()-t0,1), res["paired"][-1], {R: res["independent"][R][-1] for R in (4,16,64)}, flush=True)
out["shift"] = {
    "independent_median": {R: float(np.median(v)) for R, v in res["independent"].items()},
    "paired_median": float(np.median(res["paired"])),
    "paired_max": float(np.max(res["paired"])),
    "timeIG_index_rel_median": float(np.median(res["timeIG_index_rel"])),
}
print(out["shift"])
json.dump(out, open("results/props_shift.json", "w"), indent=1)
