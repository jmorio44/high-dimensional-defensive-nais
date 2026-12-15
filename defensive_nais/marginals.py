"""One-dimensional marginal densities of the auxiliary density.

* ``WeightedKDE1D``: weighted Gaussian kernel density estimator (Silverman bandwidth computed
  with the effective sample size).
* ``GKG1D``: weighted "GPD-KDE-GPD" density, i.e. a truncated kernel estimator in the body and
  generalized Pareto tails fitted by weighted maximum likelihood beyond the weighted quantiles of
  orders ``p_low`` and ``p_high``.
* ``DefensiveMarginal``: defensive marginal ``lam * f_j + (1 - lam) * g_j`` (Section 3.2 of the
  paper), with a quantile function obtained by tabulated inversion of the mixture cdf.
"""
import numpy as np
from scipy.special import ndtr
from scipy.stats import genpareto
from scipy.optimize import minimize as _minimize


# ---------------------------------------------------------------------------------------------
# Weighted Gaussian kernel density estimator
# ---------------------------------------------------------------------------------------------
def silverman_h(x, w):
    """Weighted Silverman rule, with the effective sample size (ESS) in place of n."""
    w = np.asarray(w, float) / np.sum(w)
    ess = 1.0 / np.sum(w ** 2)
    mu = np.sum(w * x)
    sd = np.sqrt(np.sum(w * (x - mu) ** 2))
    return 1.06 * sd * ess ** (-1 / 5)


class WeightedKDE1D:
    def __init__(self, x, w, mult=1.0, h=None):
        w = np.asarray(w, float)
        self.x = np.asarray(x, float)
        self.w = w / w.sum()
        self.h = mult * silverman_h(self.x, self.w) if h is None else h
        lo, hi = self.x.min() - 8 * self.h, self.x.max() + 8 * self.h
        self.grid = np.linspace(lo, hi, 4000)
        self.cdf_grid = self.cdf(self.grid)

    def _eval(self, t, kern, block=2_000_000):
        # evaluation by blocks: the (evaluation points x sample) matrix never exceeds ~16 MB
        t = np.asarray(t, float).ravel(); out = np.empty(len(t))
        step = max(1, block // max(len(self.x), 1))
        for s in range(0, len(t), step):
            z = (t[s:s+step, None] - self.x[None, :]) / self.h
            out[s:s+step] = kern(z) @ self.w
        return out

    def pdf(self, t):
        # explicit formula (about 10 times faster than scipy.stats.norm.pdf, same result)
        return self._eval(t, lambda z: np.exp(-0.5 * z * z)) * (0.3989422804014327 / self.h)

    def cdf(self, t):
        return self._eval(t, ndtr)

    def ppf(self, u):
        return np.interp(u, self.cdf_grid, self.grid)


# ---------------------------------------------------------------------------------------------
# Weighted "GPD - KDE - GPD" density
#   body : weighted KDE (Silverman bandwidth on the points of the body), truncated to [u_L, u_R]
#          and renormalised
#   tails: generalized Pareto distributions fitted by weighted maximum likelihood on the excesses
# ---------------------------------------------------------------------------------------------
def wquantile(x, w, p):
    o = np.argsort(x); cw = np.cumsum(w[o]) / w.sum()
    return np.interp(p, cw, x[o])


def fit_gpd_weighted(y, w, xi_min=-0.5, xi_max=1.0, min_ess=5.0):
    """Weighted maximum likelihood fit of a GPD to the excesses y > 0. Returns (sigma, xi)."""
    w = np.asarray(w, float)
    ess = w.sum() ** 2 / (w ** 2).sum() if len(w) else 0.0
    sig0 = np.sum(w * y) / w.sum() if len(w) else 1.0
    xi_fb = max(0.0, xi_min)
    if ess < min_ess:                       # too few points: exponential tail (or xi_min)
        return sig0, xi_fb
    def nll(p):
        sig, xi = np.exp(p[0]), p[1]
        lp = genpareto.logpdf(y, xi, scale=sig)
        if not np.all(np.isfinite(lp)):
            return 1e10
        return -np.sum(w * lp)
    res = _minimize(nll, [np.log(sig0), max(0.1, xi_min)], method="L-BFGS-B",
                    bounds=[(np.log(sig0) - 5, np.log(sig0) + 5), (xi_min, xi_max)])
    return float(np.exp(res.x[0])), float(res.x[1])


class GKG1D:
    def __init__(self, x, w, p_low=0.1, p_high=0.9, xi_min=-0.5):
        x = np.asarray(x, float); w = np.asarray(w, float); w = w / w.sum()
        self.uL, self.uR = wquantile(x, w, p_low), wquantile(x, w, p_high)
        lo, hi = x < self.uL, x > self.uR
        body = ~lo & ~hi
        self.PL, self.PR = w[lo].sum(), w[hi].sum()
        self.PB = 1.0 - self.PL - self.PR
        # GPD tails (excesses counted outwards)
        self.sL, self.xL = fit_gpd_weighted(self.uL - x[lo], w[lo], xi_min)
        self.sR, self.xR = fit_gpd_weighted(x[hi] - self.uR, w[hi], xi_min)
        # body: weighted KDE truncated to [uL, uR]
        self.kde = WeightedKDE1D(x[body], w[body])
        self.KL, self.KR = self.kde.cdf(np.array([self.uL, self.uR]))
        self.h = self.kde.h
        g = np.linspace(self.uL, self.uR, 2000)
        self.g_grid = g
        self.c_grid = (self.kde.cdf(g) - self.KL) / (self.KR - self.KL)

    def pdf(self, t):
        t = np.asarray(t, float); out = np.empty_like(t)
        lo, hi = t < self.uL, t > self.uR; body = ~lo & ~hi
        out[lo] = self.PL * genpareto.pdf(self.uL - t[lo], self.xL, scale=self.sL)
        out[hi] = self.PR * genpareto.pdf(t[hi] - self.uR, self.xR, scale=self.sR)
        out[body] = self.PB * self.kde.pdf(t[body]) / (self.KR - self.KL)
        return out

    def cdf(self, t):
        t = np.asarray(t, float); out = np.empty_like(t)
        lo, hi = t < self.uL, t > self.uR; body = ~lo & ~hi
        out[lo] = self.PL * genpareto.sf(self.uL - t[lo], self.xL, scale=self.sL)
        out[hi] = 1 - self.PR * genpareto.sf(t[hi] - self.uR, self.xR, scale=self.sR)
        out[body] = self.PL + self.PB * np.interp(t[body], self.g_grid, self.c_grid)
        return out

    def ppf(self, u):
        u = np.asarray(u, float); out = np.empty_like(u)
        lo, hi = u < self.PL, u > 1 - self.PR; body = ~lo & ~hi
        out[lo] = self.uL - genpareto.isf(u[lo] / self.PL, self.xL, scale=self.sL)
        out[hi] = self.uR + genpareto.isf((1 - u[hi]) / self.PR, self.xR, scale=self.sR)
        out[body] = np.interp((u[body] - self.PL) / self.PB, self.c_grid, self.g_grid)
        return out


# ---------------------------------------------------------------------------------------------
# Defensive marginal  lam f_j + (1 - lam) g_j
# ---------------------------------------------------------------------------------------------
# probability grid for the tabulated quantile function: 200 log-spaced points in each tail
# (between 1e-13 and 1e-2) and 600 equally spaced points between 0.01 and 0.99
_UG = np.concatenate([np.logspace(-13, -2, 200), np.linspace(0.01, 0.99, 600), 1 - np.logspace(-2, -13, 200)])


class DefensiveMarginal:
    """One-dimensional defensive marginal lam f_j + (1 - lam) g_j; quantile function by tabulated
    inversion of the cdf of the mixture (linear interpolation)."""
    def __init__(self, fj, gj, lam):
        self.f, self.g, self.lam = fj, gj, float(lam)
        if 0 < self.lam < 1:
            xg = np.unique(np.concatenate([fj.ppf(_UG), gj.ppf(_UG)]))
            xg = xg[np.isfinite(xg)]
            self._xg, self._Fg = xg, self.cdf(xg)
    def pdf(self, t):
        if self.lam >= 1: return self.f.pdf(t)
        if self.lam <= 0: return self.g.pdf(t)
        return self.lam * self.f.pdf(t) + (1 - self.lam) * self.g.pdf(t)
    def cdf(self, t):
        if self.lam >= 1: return self.f.cdf(t)
        if self.lam <= 0: return self.g.cdf(t)
        return self.lam * self.f.cdf(t) + (1 - self.lam) * self.g.cdf(t)
    def ppf(self, u):
        if self.lam >= 1: return self.f.ppf(u)
        if self.lam <= 0: return self.g.ppf(u)
        return np.interp(u, self._Fg, self._xg)
