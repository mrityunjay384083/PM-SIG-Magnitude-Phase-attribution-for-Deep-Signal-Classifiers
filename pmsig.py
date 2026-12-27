"""PM-SIG: Phase-Magnitude Shapley Integrated Gradients (core implementation, JAX).

Notation: x in R^N, z = rfft(x) in C^K, z_k = A_k exp(j Phi_k).
g(A, Phi) = f(irfft(A exp(j Phi), n=N)).
Baseline: (A', Phi'_r), r = 1..R, with Phi'_r i.i.d. uniform phases (phase-randomised
surrogate) and A' a reference magnitude spectrum. DC (and Nyquist for even N) keep the
phase of x, so they carry magnitude attribution only.
"""
import jax
import jax.numpy as jnp
import numpy as np

TWO_PI = 2.0 * np.pi


def wrap(a):
    """Wrap angles to (-pi, pi]."""
    return jnp.angle(jnp.exp(1j * a))


def polar(x):
    z = jnp.fft.rfft(x)
    return jnp.abs(z), jnp.angle(z)


def recon(A, Phi, n):
    return jnp.fft.irfft(A * jnp.exp(1j * Phi), n=n)


def fixed_phase_mask(n):
    """1 for bins whose phase is free, 0 for DC (and Nyquist if n even)."""
    K = n // 2 + 1
    m = np.ones(K, dtype=np.float32)
    m[0] = 0.0
    if n % 2 == 0:
        m[-1] = 0.0
    return jnp.asarray(m, dtype=jnp.zeros(()).dtype)  # float64 when x64 is enabled


def make_baseline_phases(key, Phi, R, n):
    """Uniform random phases; fixed bins inherit the phase of x."""
    K = Phi.shape[-1]
    U = jax.random.uniform(key, (R, K), minval=-np.pi, maxval=np.pi)
    msk = fixed_phase_mask(n)
    return msk * U + (1.0 - msk) * Phi[None, :]


def _nodes(m):
    return (jnp.arange(m) + 0.5) / m  # midpoint rule


def pmsig(f, x, A_ref, key, R=8, m=32, Phis_b=None):
    """Return dict with per-bin magnitude/phase attributions and scalar values.

    f: callable R^N -> R (scalar output, e.g. target logit).
    """
    n = x.shape[-1]
    A, Phi = polar(x)
    if Phis_b is None:
        Phis_b = make_baseline_phases(key, Phi, R, n)    # (R,K)
    g = lambda a, p: f(recon(a, p, n))
    dg = jax.grad(g, argnums=(0, 1))
    ts = _nodes(m)

    def one_baseline(Pb):
        dphi = wrap(Phi - Pb)                            # (K,)
        dA = A - A_ref

        def grads_at(a, p):
            return dg(a, p)

        # segment a: A' -> A at phase Pb ; magnitude
        ga = jax.vmap(lambda t: grads_at(A_ref + t * dA, Pb)[0])(ts).mean(0) * dA
        # segment b: phase Pb -> Pb+dphi at magnitude A ; phase
        gb = jax.vmap(lambda t: grads_at(A, Pb + t * dphi)[1])(ts).mean(0) * dphi
        # segment c: phase Pb -> Pb+dphi at magnitude A' ; phase
        gc = jax.vmap(lambda t: grads_at(A_ref, Pb + t * dphi)[1])(ts).mean(0) * dphi
        # segment d: A' -> A at phase Pb+dphi (== Phi) ; magnitude
        gd = jax.vmap(lambda t: grads_at(A_ref + t * dA, Pb + dphi)[0])(ts).mean(0) * dA
        v0 = g(A_ref, Pb)
        vM = g(A, Pb)
        vP = g(A_ref, Pb + dphi)
        vMP = g(A, Phi)
        # local polar gradient x input (non-path baseline comparator)
        gA0, gP0 = grads_at(A, Phi)
        return dict(a=ga, b=gb, c=gc, d=gd, v0=v0, vM=vM, vP=vP, vMP=vMP,
                    gxiA=gA0 * dA, gxiP=gP0 * dphi)

    out = jax.vmap(one_baseline)(Phis_b)
    mag = 0.5 * (out["a"] + out["d"]).mean(0)
    pha = 0.5 * (out["b"] + out["c"]).mean(0)
    res = dict(
        mag=mag, pha=pha,
        mag_Mfirst=out["a"].mean(0), pha_Mfirst=out["b"].mean(0),
        mag_Pfirst=out["d"].mean(0), pha_Pfirst=out["c"].mean(0),
        gxi_mag=out["gxiA"].mean(0), gxi_pha=out["gxiP"].mean(0),
        fx=out["vMP"].mean(), fbase=out["v0"].mean(),
        phiM_exact=0.5 * ((out["vM"] - out["v0"]) + (out["vMP"] - out["vP"])).mean(),
        phiP_exact=0.5 * ((out["vP"] - out["v0"]) + (out["vMP"] - out["vM"])).mean(),
        Phis_b=Phis_b,
    )
    return res


def cartesian_polar_split(f, x, A_ref, Phis_b, m=256):
    """Comparator: straight path in the time (equivalently Cartesian-Fourier) domain from
    x'_r = irfft(A' e^{j Phi'_r}) to x; the chain rule is applied in polar coordinates along
    that path, with finite polar increments between quadrature nodes (phase wrapped)."""
    n = x.shape[-1]
    A, Phi = polar(x)
    g = lambda a, p: f(recon(a, p, n))
    dg = jax.grad(g, argnums=(0, 1))
    zx = jnp.fft.rfft(x)
    ts = jnp.linspace(0.0, 1.0, m + 1)

    def one(Pb):
        zb = A_ref * jnp.exp(1j * Pb)
        Z = zb[None, :] + ts[:, None] * (zx - zb)[None, :]          # (m+1,K)
        Ap, Pp = jnp.abs(Z), jnp.angle(Z)
        dA = Ap[1:] - Ap[:-1]
        dP = wrap(Pp[1:] - Pp[:-1])
        Am, Pm = 0.5 * (Ap[1:] + Ap[:-1]), Pp[:-1] + 0.5 * dP
        gA, gP = jax.vmap(dg)(Am, Pm)
        return (gA * dA).sum(0), (gP * dP).sum(0), g(A_ref, Pb)

    mA, mP, fb = jax.vmap(one)(Phis_b)
    return dict(mag=mA.mean(0), pha=mP.mean(0), fbase=fb.mean())


def time_ig(f, x, A_ref, Phis_b, m=32):
    """Standard time-domain IG with the same surrogate baselines (reference only)."""
    n = x.shape[-1]
    df = jax.grad(f)
    ts = _nodes(m)

    def one(Pb):
        xb = recon(A_ref, Pb, n)
        gr = jax.vmap(lambda t: df(xb + t * (x - xb)))(ts).mean(0)
        return gr * (x - xb), f(xb)

    a, fb = jax.vmap(one)(Phis_b)
    return dict(attr=a.mean(0), fbase=fb.mean())


def rho(phiM, phiP, eps=1e-12):
    return jnp.abs(phiP) / (jnp.abs(phiM) + jnp.abs(phiP) + eps)
