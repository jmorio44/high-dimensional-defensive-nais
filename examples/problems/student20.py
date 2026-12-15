"""Heavy-tailed dependent inputs, d = 20.

Physical inputs X: Student marginals with 3 degrees of freedom and an equicorrelated Gaussian copula
(rho = 0.5); failure if G(x) = 44 - sum(x)/sqrt(20) <= 0. The method and the comparison methods are
applied in the standard Gaussian space, x = T(u) with u ~ N(0, I_20) (Nataf transformation, with
the Cholesky factor of the correlation matrix).
"""
import numpy as np
from scipy.stats import t as student, norm
from scipy.special import ndtr, stdtrit

NAME = "student20"
d, nu, rho, C = 20, 3.0, 0.5, 44.0
R = np.full((d, d), rho); np.fill_diagonal(R, 1.0)
L = np.linalg.cholesky(R); Rinv = np.linalg.inv(R); logdetR = np.linalg.slogdet(R)[1]
P_REF = 1.0160e-4                 # crude Monte Carlo, 2e8 samples, 20 320 failures (reference() below)
N, M = 2000, 2000
ERA = {"sus": 3500, "gm_k1": 3000, "vmfnm_k1": 3000}


# ---- physical space -------------------------------------------------------------------------
def u_to_x(U):                    # independent standard space -> physical inputs
    return stdtrit(nu, ndtr(U @ L.T))


def x_sample(n, rng):
    return u_to_x(rng.standard_normal((n, d)))


def G_x(X):
    return C - np.asarray(X).sum(1) / np.sqrt(d)


# ---- standard Gaussian space (used by all the methods) ----------------------------------------
F_MARG = [norm()] * d


def G(U):
    return G_x(u_to_x(np.atleast_2d(U)))


def f_logpdf(U):
    return -0.5 * (U ** 2).sum(1) - 0.5 * d * np.log(2 * np.pi)


def f_sample(n, rng):
    return rng.standard_normal((n, d))


G_STD = G


def reference(blocks=200):
    """Crude Monte Carlo with `blocks` blocks of 1e6 samples (seed 10000 + block)."""
    n = 1_000_000; k = 0
    for b in range(blocks):
        X = x_sample(n, np.random.default_rng(10_000 + b))
        k += int((G_x(X) <= 0).sum())
    ntot = n * blocks; p = k / ntot
    return p, np.sqrt((1 - p) / (p * ntot)), ntot
