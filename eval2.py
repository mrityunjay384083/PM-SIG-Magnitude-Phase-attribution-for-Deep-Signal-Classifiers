"""Revised evaluation: PM-SIG (antithetic), comparators, deletion curves, external interventions."""
import os, glob
import jax, jax.numpy as jnp, numpy as np
from pmsig2 import pmsig, cdig_polar, rho, baseline_phases

FRACS = np.linspace(0, 1, 21)


# ----------------------------------------------------------------------------- data
def load_bonn(seed, win=512, data_dir=os.environ.get("BONN_DIR", "data/bonn_eeg")):
    """Three classes: healthy (Z,O)=0, interictal (N,F)=1, ictal (S)=2. Recording-level 70/30
    split per set (seeded); non-overlapping windows of `win` samples; per-window mean removal;
    global scaling by the training standard deviation (absolute amplitude preserved)."""
    lab = {"Z": 0, "O": 0, "N": 1, "F": 1, "S": 2}
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for s, c in lab.items():
        files = sorted(glob.glob(os.path.join(data_dir, s, "*")))
        files = [f for f in files if f.lower().endswith(".txt")]
        sig = [np.loadtxt(f) for f in files]
        perm = rng.permutation(len(sig)); ntr = int(round(0.7 * len(sig)))
        for i, j in enumerate(perm):
            x = sig[j][: (len(sig[j]) // win) * win].reshape(-1, win)
            x = x - x.mean(1, keepdims=True)
            (tr if i < ntr else te).append((x, np.full(len(x), c)))
    Xtr = np.concatenate([a for a, _ in tr]); ytr = np.concatenate([b for _, b in tr])
    Xte = np.concatenate([a for a, _ in te]); yte = np.concatenate([b for _, b in te])
    sd = Xtr.std()
    return (Xtr / sd).astype(np.float32), ytr, (Xte / sd).astype(np.float32), yte, 3


# ----------------------------------------------------------------------------- interventions
def smooth_distortion(x, rng, kind, sigma, n_draws=8, J=8):
    """Smooth random spectral distortion built from J random cosines over frequency.
    kind='P': phase-only, X_k -> X_k exp(j s_k) (|X| unchanged; DC/Nyquist untouched);
    kind='M': magnitude-only, X_k -> X_k exp(s_k), energy-preserving (zero phase)."""
    n = len(x); X = np.fft.rfft(x); K = len(X); k = np.arange(K); out = []
    for _ in range(n_draws):
        c = rng.normal(0, 1, J) / np.sqrt(J); ps = rng.uniform(0, 2 * np.pi, J)
        s = sigma * sum(c[i] * np.cos(np.pi * (i + 1) * k / (K - 1) + ps[i]) for i in range(J))
        if kind == "P":
            Y = X * np.exp(1j * (s - s[0])); Y[0] = X[0]
            if n % 2 == 0:
                Y[-1] = X[-1]
        else:
            Y = X * np.exp(s); Y *= np.sqrt((np.abs(X) ** 2).sum() / ((np.abs(Y) ** 2).sum() + 1e-12))
        out.append(np.fft.irfft(Y, n=n))
    return np.array(out, np.float32)


SIGMA_P, SIGMA_M = np.pi, 1.0


# ----------------------------------------------------------------------------- runner
def make_run(logits_fn, A_ref, analysis, synthesis, free, R=16, m=32, m_cdig=128, R_del=8, chunk=4):
    A_ref = jnp.asarray(A_ref)

    @jax.jit
    def cd_chunk(x, c, P):
        f = lambda xx: logits_fn(xx)[c]
        return cdig_polar(f, x, A_ref, P, analysis, synthesis, m=m_cdig)

    @jax.jit
    def core(x, c, key, cdM, cdP):
        f = lambda xx: logits_fn(xx)[c]
        r = pmsig(f, x, A_ref, None, analysis, synthesis, free, R=R, m=m, Phis_b=key)
        cd = dict(mag=cdM, pha=cdP)
        C = analysis(x); A, Phi = jnp.abs(C), jnp.angle(C)
        Af, Pf, fr = A.reshape(-1), Phi.reshape(-1), free.reshape(-1)
        Arf = A_ref.reshape(-1)
        P_b = r["Phis_b"][:R_del].reshape(R_del, -1)
        Kc = Af.shape[0]
        nfeat = Kc + jnp.sum(fr)

        def curve(sm, sp, sign):
            s = jnp.concatenate([sm.reshape(-1), jnp.where(fr > 0, sp.reshape(-1), jnp.nan)]) * sign
            s = jnp.where(jnp.isnan(s), -jnp.inf, s)
            order = jnp.argsort(-s)
            rank = jnp.empty_like(order).at[order].set(jnp.arange(2 * Kc))

            def at(q):
                rem = rank < jnp.round(q * nfeat)
                rA, rP = rem[:Kc], rem[Kc:] & (fr > 0)

                def pb(Pb):
                    Aq = jnp.where(rA, Arf, Af); Pq = jnp.where(rP, Pb, Pf)
                    return f(synthesis((Aq * jnp.exp(1j * Pq)).reshape(C.shape)))
                return jax.vmap(pb)(P_b).mean()
            return jax.vmap(at)(jnp.asarray(FRACS))

        meths = {"pmsig": (r["mag"], r["pha"]), "mfirst": (r["mag_Mfirst"], r["pha_Mfirst"]),
                 "pfirst": (r["mag_Pfirst"], r["pha_Pfirst"]), "cdig": (cd["mag"], cd["pha"]),
                 "gxi": (r["gxi_mag"], r["gxi_pha"])}
        curves = {k: (curve(a, b, 1.0), curve(a, b, -1.0)) for k, (a, b) in meths.items()}
        # random order
        rnd = jnp.sin(1e3 * jnp.arange(2 * Kc) * (1.0 + jnp.abs(key).sum()))  # pseudo-random order from the draw
        curves["random"] = (curve(rnd[:Kc], rnd[Kc:], 1.0), curve(rnd[:Kc], rnd[Kc:], 1.0))
        sums = {k: (a.sum(), b.sum()) for k, (a, b) in meths.items()}
        return r, sums, curves

    def run(x, c, key):
        C = analysis(x)
        Pb = baseline_phases(key, jnp.angle(C), free, R, True)
        parts = [cd_chunk(x, c, Pb[i:i + chunk]) for i in range(0, R, chunk)]
        cdM = sum(p["mag"] for p in parts) / len(parts); cdP = sum(p["pha"] for p in parts) / len(parts)
        return core(x, c, Pb, cdM, cdP)

    return run


def explain_set(run, logits_batch, X, cls, key, rng):
    rows = []
    for i in range(len(X)):
        key, k1 = jax.random.split(key)
        x = jnp.asarray(X[i]); c = int(cls[i])
        r, sums, curves = run(x, c, k1)
        f0 = float(r["fx"])
        lp = logits_batch(smooth_distortion(X[i], rng, "P", SIGMA_P))[:, c]
        lm = logits_batch(smooth_distortion(X[i], rng, "M", SIGMA_M))[:, c]
        lp2 = logits_batch(smooth_distortion(X[i], rng, "P", 2 * SIGMA_P))[:, c]
        lm2 = logits_batch(smooth_distortion(X[i], rng, "M", 2 * SIGMA_M))[:, c]
        row = dict(target=float(r["fx"] - r["fbase"]), fx=f0, fbase=float(r["fbase"]),
                   phiM_exact=float(r["phiM_exact"]), phiP_exact=float(r["phiP_exact"]),
                   inter=float(r["inter"]),
                   dP=float(np.mean(np.abs(lp - f0))), dM=float(np.mean(np.abs(lm - f0))),
                   dP2=float(np.mean(np.abs(lp2 - f0))), dM2=float(np.mean(np.abs(lm2 - f0))))
        for k, (a, b) in sums.items():
            row[f"{k}_M"] = float(a); row[f"{k}_P"] = float(b)
        for k, (mo, le) in curves.items():
            row[f"morf_{k}"] = np.asarray(mo).tolist(); row[f"lerf_{k}"] = np.asarray(le).tolist()
        rows.append(row)
    return rows
