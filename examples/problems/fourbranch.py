"""Four-branch series system, d = 2.

Standard Gaussian inputs; failure if G(x) <= 0 with
    G(x) = min(3 + 0.1 (x1 - x2)^2 - (x1 + x2)/sqrt(2), 3 + 0.1 (x1 - x2)^2 + (x1 + x2)/sqrt(2),
               (x1 - x2) + 7/sqrt(2), (x2 - x1) + 7/sqrt(2)).
"""
import numpy as np
from scipy.stats import norm

NAME = "fourbranch"
d = 2
F_MARG = [norm()] * d
P_REF = 2.2253e-3                 # crude Monte Carlo, 2e8 samples (reference() below)
N, M = 2000, 2000                 # samples per iteration and final samples of the proposed method
# ERA comparison methods: number of samples per level (iCE codes run with delta = 2.5)
ERA = {"sus": 3500, "gm_k1": 3000, "gm_k4": 3000, "vmfnm_k1": 3000, "vmfnm_k4": 3000}


def G(X, k=7.0):
    x1, x2 = X[:, 0], X[:, 1]
    return np.minimum.reduce([3 + 0.1 * (x1 - x2) ** 2 - (x1 + x2) / np.sqrt(2),
                              3 + 0.1 * (x1 - x2) ** 2 + (x1 + x2) / np.sqrt(2),
                              (x1 - x2) + k / np.sqrt(2),
                              (x2 - x1) + k / np.sqrt(2)])


def f_logpdf(X):
    return -0.5 * (X ** 2).sum(1) - 0.5 * d * np.log(2 * np.pi)


def f_sample(n, rng):
    return rng.standard_normal((n, d))


G_STD = G                         # performance function in the standard Gaussian space (ERA codes)


def reference():
    """Crude Monte Carlo with 200 blocks of 1e6 samples (seed 10000 + block)."""
    n = nf = 0
    for b in range(200):
        Z = np.random.default_rng(10_000 + b).standard_normal((1_000_000, 2))
        nf += int((G(Z) <= 0).sum()); n += 1_000_000
    p = nf / n
    return p, np.sqrt((1 - p) / (n * p)), n
