"""PM-SIG for a general analysis/synthesis pair (DFT or STFT), with antithetic surrogates.

coeffs = analysis(x) (complex array of any shape); synthesis(coeffs) -> x.
g(A, Phi) = f(synthesis(A * exp(j Phi))).
Fixed-phase coefficients (DC/Nyquist of each real spectrum) keep the phase of x.
Antithetic surrogates: draws come in pairs (U, U + pi) on the free coefficients.
"""
import jax, jax.numpy as jnp, numpy as np


def wrap(a):
    return jnp.angle(jnp.exp(1j * a))


# ----------------------------------------------------------------------------- transforms
def dft_pair(n):
    K = n // 2 + 1
    free = np.ones(K); free[0] = 0
    if n % 2 == 0:
        free[-1] = 0
    return (lambda x: jnp.fft.rfft(x)), (lambda c: jnp.fft.irfft(c, n=n)), jnp.asarray(free)


def stft_pair(n, win=64, hop=32):
    """Circular STFT with a periodic Hann window (COLA at 50% overlap); exact inverse by
    weighted overlap-add. coeffs shape: (frames, win//2+1)."""
    assert n % hop == 0
    T = n // hop
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win) / win)
    idx = (np.arange(T)[:, None] * hop + np.arange(win)[None, :]) % n           # (T,win)
    wsum = np.zeros(n)
    for t in range(T):
        wsum[idx[t]] += w ** 2
    w_j, idx_j, wsum_j = jnp.asarray(w), jnp.asarray(idx), jnp.asarray(wsum)
    Kf = win // 2 + 1
    free = np.ones((T, Kf)); free[:, 0] = 0; free[:, -1] = 0

    def analysis(x):
        return jnp.fft.rfft(x[idx_j] * w_j[None, :], axis=1)

    def synthesis(c):
        fr = jnp.fft.irfft(c, n=win, axis=1) * w_j[None, :]
        y = jnp.zeros(n, dtype=fr.dtype).at[idx_j.reshape(-1)].add(fr.reshape(-1))
        return y / wsum_j

    return analysis, synthesis, jnp.asarray(free)


# ----------------------------------------------------------------------------- baselines
def baseline_phases(key, Phi, free, R, antithetic=True):
    shape = (R // 2 if antithetic else R,) + Phi.shape
    U = jax.random.uniform(key, shape, minval=-np.pi, maxval=np.pi, dtype=Phi.dtype)
    if antithetic:
        U = jnp.concatenate([U, wrap(U + np.pi)], axis=0)
    return free * U + (1.0 - free) * Phi[None]


# ----------------------------------------------------------------------------- PM-SIG
def pmsig(f, x, A_ref, key, analysis, synthesis, free, R=16, m=32, antithetic=True, Phis_b=None):
    C = analysis(x)
    A, Phi = jnp.abs(C), jnp.angle(C)
    if Phis_b is None:
        Phis_b = baseline_phases(key, Phi, free, R, antithetic)
    g = lambda a, p: f(synthesis(a * jnp.exp(1j * p)))
    dg = jax.grad(g, argnums=(0, 1))
    ts = (jnp.arange(m) + 0.5) / m
    dA = A - A_ref

    def one(Pb):
        dphi = wrap(Phi - Pb)
        ga = jax.vmap(lambda t: dg(A_ref + t * dA, Pb)[0])(ts).mean(0) * dA
        gb = jax.vmap(lambda t: dg(A, Pb + t * dphi)[1])(ts).mean(0) * dphi
        gc = jax.vmap(lambda t: dg(A_ref, Pb + t * dphi)[1])(ts).mean(0) * dphi
        gd = jax.vmap(lambda t: dg(A_ref + t * dA, Pb + dphi)[0])(ts).mean(0) * dA
        v0, vM, vP, vMP = g(A_ref, Pb), g(A, Pb), g(A_ref, Pb + dphi), g(A, Phi)
        gA0, gP0 = dg(A, Phi)
        return dict(a=ga, b=gb, c=gc, d=gd, v0=v0, vM=vM, vP=vP, vMP=vMP,
                    gxiA=gA0 * dA, gxiP=gP0 * dphi)

    o = jax.vmap(one)(Phis_b)
    mean = lambda z: z.mean(0)
    return dict(
        mag=0.5 * mean(o["a"] + o["d"]), pha=0.5 * mean(o["b"] + o["c"]),
        mag_Mfirst=mean(o["a"]), pha_Mfirst=mean(o["b"]),
        mag_Pfirst=mean(o["d"]), pha_Pfirst=mean(o["c"]),
        gxi_mag=mean(o["gxiA"]), gxi_pha=mean(o["gxiP"]),
        fx=mean(o["vMP"]), fbase=mean(o["v0"]),
        phiM_exact=0.5 * mean(o["vM"] - o["v0"] + o["vMP"] - o["vP"]),
        phiP_exact=0.5 * mean(o["vP"] - o["v0"] + o["vMP"] - o["vM"]),
        inter=mean(o["vMP"] - o["vM"] - o["vP"] + o["v0"]),
        Phis_b=Phis_b,
    )


def cdig_polar(f, x, A_ref, Phis_b, analysis, synthesis, m=128):
    """Cross-domain IG path (straight line in the complex coefficient domain, cf. Kechris et
    al.) from the surrogate to x; the line integral is decomposed exactly into its radial
    (magnitude) and angular (phase) parts by the chain rule in polar coordinates."""
    C = analysis(x)
    g = lambda a, p: f(synthesis(a * jnp.exp(1j * p)))
    dg = jax.grad(g, argnums=(0, 1))
    ts = jnp.linspace(0.0, 1.0, m + 1)

    def one(Pb):
        Cb = A_ref * jnp.exp(1j * Pb)

        def seg(i):
            z0 = Cb + ts[i] * (C - Cb); z1 = Cb + ts[i + 1] * (C - Cb)
            a0, a1 = jnp.abs(z0), jnp.abs(z1)
            p0 = jnp.angle(z0); dp = wrap(jnp.angle(z1) - p0)
            gA, gP = dg(0.5 * (a0 + a1), p0 + 0.5 * dp)
            return gA * (a1 - a0), gP * dp
        mA, mP = jax.vmap(seg)(jnp.arange(m))
        return mA.sum(0), mP.sum(0)

    mA, mP = jax.vmap(one)(Phis_b)
    return dict(mag=mA.mean(0), pha=mP.mean(0))


def rho(M, P, eps=1e-12):
    return abs(P) / (abs(M) + abs(P) + eps)
