"""Numerical verification of P1 (completeness), P2 (dummy) and P3 (shift invariance), float64."""
import json
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, numpy as np
from pmsig import pmsig, fixed_phase_mask, time_ig
from data import synth_task, load_ucr
from model import train, logits

out = {}
# ---------- P1/P2 with analytic models on synthetic task-P signals ----------
X, y = synth_task("P", 60, seed=7)
X = X.astype(np.float64)
N = X.shape[1]; K = N // 2 + 1
A_ref = jnp.asarray(np.abs(np.fft.rfft(X, axis=1)).mean(0))
w = jax.random.normal(jax.random.PRNGKey(3), (K,), dtype=jnp.float64)
msk = fixed_phase_mask(N)
fM = lambda x: jnp.dot(w, jnp.log(jnp.abs(jnp.fft.rfft(x)) ** 2 + 1e-3))     # magnitude-only


def fP(x):                                                                    # phase-only
    z = jnp.fft.rfft(x); u = msk * z / (jnp.abs(z) + 1e-12)
    return 0.1 * jax.nn.logsumexp(jnp.fft.irfft(u, n=N) / 0.1)


for nm, f in (("mag_only", fM), ("phase_only", fP)):
    for m in (16, 32, 64, 128):
        run = jax.jit(lambda x, k: pmsig(f, x, A_ref, k, R=8, m=m))
        ce, leak = [], []
        for i in range(len(X)):
            r = run(jnp.asarray(X[i]), jax.random.PRNGKey(i))
            tgt = float(r["fx"] - r["fbase"])
            tot = float(r["mag"].sum() + r["pha"].sum())
            ce.append(abs(tot - tgt) / (abs(tgt) + 1e-12))
            other = float(r["pha"].sum()) if nm == "mag_only" else float(r["mag"].sum())
            leak.append(abs(other) / (abs(tgt) + 1e-12))
        out[f"{nm}_m{m}"] = dict(compl_err_median=float(np.median(ce)), compl_err_max=float(np.max(ce)),
                                 leak_max=float(np.max(leak)))
        print(nm, m, out[f"{nm}_m{m}"])

json.dump(out, open("results/props_p12.json", "w"), indent=1)
