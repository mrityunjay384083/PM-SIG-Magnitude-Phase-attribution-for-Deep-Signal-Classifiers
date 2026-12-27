"""Magnitude-phase interaction for a general analysis/synthesis pair.

With g(A, Phi) = f(synthesis(A * exp(j Phi))), baseline (A_ref, Phi_b), delta = A - A_ref and
Delta = wrap(Phi - Phi_b), the output change splits exactly into three parts:

    f(x) - f(x') = sum_k mu_k + sum_l pi_l + sum_{k,l} J_kl,

    mu_k = delta_k int_0^1 d g/dA_k (A_s, Phi_b) ds                 (magnitude main effect)
    pi_l = Delta_l int_0^1 d g/dPhi_l (A_ref, Phi_t) dt              (phase main effect)
    J_kl = delta_k Delta_l int int d2 g/dA_k dPhi_l (A_s, Phi_t) ds dt   (interaction matrix)

and sum_{k,l} J_kl = I = v(MP) - v(M) - v(P) + v(0). Row sums of J equal the difference of
the magnitude maps of the two single orderings (P-first minus M-first), column sums the
difference of their phase maps (M-first minus P-first); both are available from the four
PM-SIG paths without second derivatives (see `marginal_interaction`).

J itself needs second derivatives. ReLU networks have zero second derivatives almost
everywhere, so J is computed for a SoftPlus version of the network, as proposed for
Integrated Hessians (Janizek et al., JMLR 2021)."""
import jax, jax.numpy as jnp, numpy as np
from pmsig2 import wrap


def _g(f, synthesis):
    return lambda a, p: f(synthesis(a * jnp.exp(1j * p)))


def interaction_matrix(f, x, A_ref, Phis_b, analysis, synthesis, S=8, bands=None):
    """Average over the surrogates in Phis_b of the integrated cross-Hessian.

    bands=None: full (K, K) matrix (one forward-over-reverse pass per phase coordinate and
    node); bands = (nb, K) 0/1 masks: (K, nb) matrix J[:, b] = sum_{l in band b} J_kl, which
    needs nb passes per node. Midpoint rule with S x S nodes on [0, 1]^2.
    Returns J (averaged), I (averaged, exact from four forward passes per surrogate)."""
    C = analysis(x)
    A, Phi = jnp.abs(C), jnp.angle(C)
    g = _g(f, synthesis)
    gA = jax.grad(g, argnums=0)
    dA = A - A_ref
    nodes = (jnp.arange(S) + 0.5) / S
    st = jnp.stack(jnp.meshgrid(nodes, nodes, indexing="ij"), -1).reshape(-1, 2)

    def one(Pb):
        dphi = wrap(Phi - Pb)

        if bands is None:
            def node(z):
                a, p = A_ref + z[0] * dA, Pb + z[1] * dphi
                return jax.jacfwd(lambda pp: gA(a, pp))(p)          # (K, K): d2g/dA_k dPhi_l
            H = jax.lax.map(node, st).mean(0)
            J = dA[:, None] * H * dphi[None, :]
        else:
            dirs = bands * dphi[None, :]                              # (nb, K)

            def node(z):
                a, p = A_ref + z[0] * dA, Pb + z[1] * dphi
                jv = lambda v: jax.jvp(lambda pp: gA(a, pp), (p,), (v,))[1]
                return jax.vmap(jv)(dirs).T                           # (K, nb)
            J = dA[:, None] * jax.lax.map(node, st).mean(0)
        I = g(A, Phi) - g(A, Pb) - g(A_ref, Phi) + g(A_ref, Pb)
        return J, I

    J, I = jax.lax.map(one, Phis_b)
    return J.mean(0), I.mean(0)


def marginal_interaction(res):
    """Row and column sums of J from the single-ordering maps returned by pmsig2.pmsig:
    iota_M = m^{P-first} - m^{M-first}, iota_P = p^{M-first} - p^{P-first}. Each sums to I.
    PM-SIG: m = m^{M-first} + iota_M / 2 and p = p^{P-first} + iota_P / 2."""
    return res["mag_Pfirst"] - res["mag_Mfirst"], res["pha_Mfirst"] - res["pha_Pfirst"]


def band_masks(K, edges):
    """0/1 masks (nb, K) for bands [edges[i], edges[i+1])."""
    m = np.zeros((len(edges) - 1, K))
    for i in range(len(edges) - 1):
        m[i, edges[i]:edges[i + 1]] = 1.0
    return jnp.asarray(m)


class CrossHessian:
    """Loop-based evaluation of the interaction matrix for g(a, p, c) = logit c of the model at
    polar coordinates (a, p). One jitted node function (K forward-over-reverse passes) is
    compiled once and reused for all nodes, surrogates and signals."""

    def __init__(self, g):
        gA = jax.grad(g, argnums=0)
        self.H = jax.jit(lambda a, p, c: jax.jacfwd(lambda pp: gA(a, pp, c))(p))
        self.g = jax.jit(g)

    def matrix(self, A, A_ref, Phi, Phis_b, c, S=16):
        """Returns J (K, K) averaged over surrogates, the interaction I of each surrogate, and
        the per-surrogate sums of J (completeness check)."""
        A, A_ref, Phi = jnp.asarray(A), jnp.asarray(A_ref), jnp.asarray(Phi)
        dA = A - A_ref
        nodes = (np.arange(S) + 0.5) / S
        Js, Is = [], []
        for Pb in Phis_b:
            dphi = wrap(Phi - Pb)
            Hm = 0.0
            for s in nodes:
                a = A_ref + s * dA
                for t in nodes:
                    Hm = Hm + self.H(a, Pb + t * dphi, c)
            Js.append(np.asarray(dA[:, None] * (Hm / S**2) * dphi[None, :]))
            Is.append(float(self.g(A, Phi, c) - self.g(A, Pb, c) - self.g(A_ref, Phi, c) + self.g(A_ref, Pb, c)))
        Js = np.stack(Js)
        return Js.mean(0), np.array(Is), Js.sum(axis=(1, 2))
