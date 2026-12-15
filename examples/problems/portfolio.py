"""Credit portfolio, d = 251, after Chiron, Genest, Morio and Dubreuil
(RESS 2023, Section 3.3).

250 losses Z with a multivariate Student distribution (nu = 4, dispersion matrix D with diagonal
9 - 8 rho^2 and off-diagonal entries rho^2, rho = 0.25), written with their stochastic
representation in terms of 251 independent standard Gaussian inputs V = (eps_1, ..., eps_250, xi):
    W = F_chi2(4)^{-1}(Phi(xi)),   Z = A eps / sqrt(W / nu),   A A^T = D.
Failure if at least 125 of the 250 losses exceed 0.5 sqrt(250): G(V) = 124.5 - #{i : Z_i > thr}.
The failure probability is known exactly (two-dimensional quadrature, reference() below).
"""
import numpy as np
from scipy.stats import norm, binom
from scipy.special import gammaincinv, log_ndtr

NAME = "portfolio"
n_loss, nu, rho = 250, 4.0, 0.25
D = np.full((n_loss, n_loss), rho ** 2); np.fill_diagonal(D, 9 - 8 * rho ** 2)
A = np.linalg.cholesky(D)
thr = 0.5 * np.sqrt(250)
L_FAIL = 125
d = n_loss + 1                    # 251
F_MARG = [norm()] * d
P_REF = 1.1065e-5                 # exact (reference() below)
N, M = 5000, 10000
ERA = {"sus": 10000, "gm_k1": 5000, "vmfnm_k1": 5000}


def to_Z(V):
    eps, xi = V[:, :n_loss], np.clip(V[:, n_loss], -37.0, 37.0)
    W = 2.0 * gammaincinv(nu / 2, np.exp(log_ndtr(xi)))      # quantile of the chi2(4) distribution
    W = np.maximum(W, 1e-300)
    return (eps @ A.T) / np.sqrt(W / nu)[:, None]


def G(V):
    return (L_FAIL - 0.5) - (to_Z(np.atleast_2d(V)) > thr).sum(1)


G_STD = G


def f_logpdf(V):
    return -0.5 * (V ** 2).sum(1) - 0.5 * V.shape[1] * np.log(2 * np.pi)


def f_sample(n, rng):
    return rng.standard_normal((n, d))


def p_exact(l, n=3001, lim=9.0):
    """P(L >= l): given (W, eta), L ~ Binomial(250, pi(W, eta)) with
    Z_i = (sqrt(9 - 9 rho^2) e_i + rho eta) / sqrt(W / nu), so that
    pi = Phi((rho eta - thr sqrt(W / nu)) / sqrt(9 - 9 rho^2));
    two-dimensional integral over the standard Gaussian (xi, eta), trapezoidal rule on a fine grid."""
    x = np.linspace(-lim, lim, n)
    xi, eta = np.meshgrid(x, x, indexing="ij")
    W = 2.0 * gammaincinv(nu / 2, np.exp(log_ndtr(xi)))
    pi = norm.cdf((rho * eta - thr * np.sqrt(W / nu)) / np.sqrt(9 - 9 * rho ** 2))
    tail = binom.sf(l - 1, n_loss, pi)                    # P(L >= l | xi, eta)
    wgt = norm.pdf(xi) * norm.pdf(eta)
    return np.trapezoid(np.trapezoid(tail * wgt, x, axis=1), x)


def diagnostics(r):
    lam = np.array(r["hist"]["lam_j"][-1]) if r["hist"]["lam_j"] else np.ones(d)
    return {"lam_xi": lam[-1], "n_eps_learned": int((lam[:-1] < 0.5).sum())}


def reference():
    p = p_exact(L_FAIL)
    print(f"finer grid: {p_exact(L_FAIL, n=6001, lim=10.0):.5e}")
    return p, 0.0, None
