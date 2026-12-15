"""Stochastic Duffing oscillator, d = 100, after Chiron, Genest, Morio and
Dubreuil (RESS 2023, Section 3.2).

    m z'' + c z' + k (z + gam z^3) = f(t, X),   z(0) = 0, z'(0) = 1.5,
    f(t, X) = -m sigma sum_{i=0}^{d/2-1} [X_{i+1} cos(w_i t) + X_{d/2+i+1} sin(w_i t)],
    w_i = i dw, dw = 30 pi / d, sigma = sqrt(2 S dw), S = 0.005,

integrated by the explicit Euler scheme with time step 0.004 up to T = 1.996 s (as in the code used
by Chiron et al.). Since w_0 = 0, the input X_{d/2+1} multiplies sin(0) = 0 and has no effect.
Failure if z(T) >= 0.1 (upper mode) or z(T) <= -0.06 (lower mode): G = min(0.1 - z(T), z(T) + 0.06).
"""
import numpy as np
from scipy.stats import norm

NAME = "duffing"
d = 100
M_, C_, K_, GAM = 1000.0, 200 * np.pi, 1000 * (2 * np.pi) ** 2, 1.0
S, T_END, ZC1, ZC2 = 0.005, 2.0, 0.1, -0.06
P_REF, P_UP, P_LOW = 4.3200e-4, 3.1583e-4, 1.1617e-4      # crude Monte Carlo, 1e8 samples, 43 200 failures
#                                                           (31 583 in the upper mode, 11 617 in the lower mode)
N, M = 5000, 10000
ERA = {"sus": 10000, "gm_k1": 5000, "gm_k2": 5000, "vmfnm_k1": 5000, "vmfnm_k2": 5000}
F_MARG = [norm()] * d


def make_model(d, dt=0.004):
    dw = 30 * np.pi / d; sigma = np.sqrt(2 * S * dw)
    w = dw * np.arange(0, d // 2)
    t_k = np.arange(0, T_END, dt)
    B = np.vstack([np.cos(np.outer(w, t_k)), np.sin(np.outer(w, t_k))])   # (d, len(t_k))
    def z_end(X):
        F = -M_ * sigma * (X @ B)
        z = np.zeros(len(X)); v = np.full(len(X), 1.5)
        for i in range(len(t_k) - 1):
            z, v = z + dt * v, v + dt * (-C_ * v - K_ * (z + GAM * z ** 3) + F[:, i]) / M_
        return z
    def G(X, chunk=20000):
        out = np.empty(len(X))
        for s in range(0, len(X), chunk):
            z = z_end(X[s:s + chunk]); out[s:s + chunk] = np.minimum(ZC1 - z, z - ZC2)
        return out
    return G, z_end


G, z_end = make_model(d)
G_STD = G


def f_logpdf(X):
    return -0.5 * (X ** 2).sum(1) - 0.5 * d * np.log(2 * np.pi)


def f_sample(n, rng):
    return rng.standard_normal((n, d))


def diagnostics(r):
    """Contributions of the two failure modes to the estimate of a run of the proposed method."""
    up = z_end(r["X"]) >= 0.1
    return {"p_up": np.mean(r["terms"] * up), "p_low": np.mean(r["terms"] * ~up)}


def reference(total=100_000_000, chunk=20000):
    """Crude Monte Carlo by blocks of 20 000 samples (seed 10000 + block)."""
    n = up = low = 0
    for blk in range(total // chunk):
        X = np.random.default_rng(10_000 + blk).standard_normal((chunk, d))
        z = z_end(X); g = np.minimum(0.1 - z, z + 0.06)
        up += int(((g <= 0) & (z >= 0.1)).sum()); low += int(((g <= 0) & (z < 0.1)).sum()); n += chunk
    nf = up + low; p = nf / n
    print(f"upper mode {up / n:.5e}, lower mode {low / n:.5e}")
    return p, 1 / np.sqrt(nf), n
