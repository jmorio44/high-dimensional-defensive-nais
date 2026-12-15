"""Smoothing parameter of the improved cross-entropy scheme and tempering of the weights."""
import numpy as np
from scipy.stats import norm


def temper_eta(w, target):
    """Largest eta in (0, 1] such that ESS(w**eta) >= target (bisection)."""
    lw = np.log(w)
    def ess(eta):
        v = np.exp(eta * (lw - lw.max()))
        return v.sum() ** 2 / (v ** 2).sum()
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ess(mid) >= target else (lo, mid)
    return lo


def ice_sigma(g, sigma_prev, delta):
    """sigma_k of iCE: CV(Phi(-g/sigma) / Phi(-g/sigma_prev)) = delta on (0, sigma_prev).
    The coefficient of variation decreases with sigma, so the equation is solved by bisection on
    log(sigma), which is more robust than a minimisation (the criterion has plateaus, for instance
    when a single point dominates)."""
    den = 0.5 if not np.isfinite(sigma_prev) else norm.cdf(-g / sigma_prev)
    def cv(ls):
        r = norm.cdf(-g / np.exp(ls)) / den
        m = r.mean()
        return r.std() / m if m > 0 else np.inf
    hi = np.log(sigma_prev) if np.isfinite(sigma_prev) else np.log(10 * np.std(g) + 1e-12)
    lo = hi - 30.0
    if cv(hi) >= delta:          # even the largest allowed sigma exceeds the target
        return float(np.exp(hi))
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if cv(mid) > delta:
            lo = mid
        else:
            hi = mid
    return float(np.exp(hi))
