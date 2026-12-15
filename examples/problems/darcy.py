"""One-dimensional Darcy flow through a random conductivity field, d = 101,
after Uribe-Castillo (2020), Ehre et al. (2024) and Beh et al. (2025).

    d/dy( kappa(y) du/dy ) = -J(y),  y in (0, 1),
    flux imposed at y = 0: kappa(0) du/dy(0) = F = 2 - sqrt(0.5) x_1  (F ~ N(2, 0.5)),  u(1) = 1,
    J(y) = 0.8 * sum_{i=1..4} density of N(0.2 i, 0.05^2) at y,
    log kappa = 1 + sqrt(0.3) * sum_{i=1}^{d-1} sqrt(theta_i) phi_i(y) x_{i+1}   (variance 0.3),
    correlation kernel exp(-|y - y'| / 0.1), analytical eigenpairs (Ghanem and Spanos, 1991).
    G(x) = 2.7 - max_y u(y, x), with y discretised in 500 equal segments (trapezoidal rule).
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import norm

NAME = "darcy"


def kl_exp(n, ell=0.1, L=1.0):
    """First n eigenpairs of the kernel exp(-|y - y'| / ell) on [0, L] (Ghanem and Spanos)."""
    a, c = L / 2, 1 / ell
    roots, k = [], 0
    while len(roots) < n + 2:
        roots.append(('even', brentq(lambda w: c - w * np.tan(w * a), k * np.pi / a + 1e-12, (k + 0.5) * np.pi / a - 1e-12)))
        roots.append(('odd', brentq(lambda w: w + c * np.tan(w * a), (k + 0.5) * np.pi / a + 1e-12, (k + 1) * np.pi / a - 1e-12)))
        k += 1
    pairs = []
    for kind, w in roots:
        lam = 2 * c / (w ** 2 + c ** 2)
        if kind == 'even':
            phi = lambda y, w=w: np.cos(w * (y - a)) / np.sqrt(a + np.sin(2 * w * a) / (2 * w))
        else:
            phi = lambda y, w=w: np.sin(w * (y - a)) / np.sqrt(a - np.sin(2 * w * a) / (2 * w))
        pairs.append((lam, phi))
    pairs.sort(key=lambda t: -t[0])
    return pairs[:n]


d, N_SEG, THRESHOLD = 101, 500, 2.7
_y = np.linspace(0, 1, N_SEG + 1); _h = 1 / N_SEG
_B = np.array([np.sqrt(l) * p(_y) for l, p in kl_exp(d - 1)])                 # (d-1) x (N_SEG+1)
_Jint = 0.8 * sum(ndtr((_y - 0.2 * i) / 0.05) - ndtr(-0.2 * i / 0.05) for i in range(1, 5))   # integral of J from 0 to y


def u_field(X):
    """Field u at the 501 nodes, for each row of X (n x d)."""
    X = np.atleast_2d(X)
    kap = np.exp(1.0 + np.sqrt(0.3) * (X[:, 1:] @ _B))
    flux = (2.0 - np.sqrt(0.5) * X[:, 0])[:, None] - _Jint[None, :]           # kappa du/dy
    du = flux / kap
    seg = 0.5 * (du[:, 1:] + du[:, :-1]) * _h
    cum = np.cumsum(seg[:, ::-1], axis=1)[:, ::-1]                              # integral from y_i to 1
    return np.concatenate([1.0 - cum, np.ones((len(X), 1))], axis=1)


def G(X):
    X = np.atleast_2d(X); out = np.empty(len(X))
    for i in range(0, len(X), 20000):
        out[i:i + 20000] = THRESHOLD - u_field(X[i:i + 20000]).max(1)
    return out


G_STD = G
F_MARG = [norm()] * d
P_REF = 7.71e-6                  # crude Monte Carlo, 1e9 samples, 7710 failures
N, M = 5000, 10000
ERA = {"sus": 7000, "gm_k1": 10000, "vmfnm_k1": 10000}


def f_logpdf(X):
    return -0.5 * (X ** 2).sum(1) - 0.5 * d * np.log(2 * np.pi)


def f_sample(n, rng):
    return rng.standard_normal((n, d))


def reference(total=1_000_000_000, chunk=100_000, part=0, nparts=1):
    """Crude Monte Carlo by blocks of 1e5 samples (seed [2026, block]); the blocks can be split
    into `nparts` parts run separately (block b belongs to part b mod nparts)."""
    n = k = 0
    for b in range(part, total // chunk, nparts):
        X = np.random.default_rng([2026, b]).standard_normal((chunk, d))
        k += int((G(X) <= 0).sum()); n += chunk
    p = k / n
    return p, 1 / np.sqrt(max(k, 1)), n
