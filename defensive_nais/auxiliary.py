"""Auxiliary density of the method (Section 3 of the paper), in Sklar form:

    q(x) = [(1 - kappa) c_tree(F~(x)) + kappa] * prod_j f~_j(x_j),
    f~_j = lam_j f_j + (1 - lam_j) g_j,

where g_j is a weighted GPD-KDE-GPD marginal, c_tree is a one-tree vine of nonparametric (TLL)
pair copulas and kappa is the weight of the independence copula. The weights lam_j, kappa and the
bandwidth multiplier of the pair copulas are all estimated by held-out weighted cross-entropy on two
random halves of the sample.
"""
import numpy as np
import pyvinecopulib as pv
from .marginals import GKG1D, DefensiveMarginal

EPS = 1e-10


def em_weight(l1, l2, wn, n_iter=500, tol=1e-9):
    """Weight lam of the mixture lam e^{l1} + (1 - lam) e^{l2} that maximises
    sum_i wn_i log(...), by expectation-maximisation in log scale (start 0.5, at most n_iter
    iterations, stop when the update is smaller than tol)."""
    lam = 0.5
    for _ in range(n_iter):
        a = np.log(lam) + l1 if lam > 0 else np.full_like(l1, -np.inf)
        b = np.log1p(-lam) + l2 if lam < 1 else np.full_like(l2, -np.inf)
        r = np.exp(a - np.logaddexp(a, b))
        new = float(np.sum(wn * r))
        if abs(new - lam) < tol:
            return new
        lam = new
    return lam


class AuxiliaryDensity:
    """Defensive marginals + one-tree TLL vine + defensive (independence) copula.

    Parameters
    ----------
    X : (n, d) array, samples.
    w : (n,) array, nonnegative weights (tempered and truncated importance weights).
    f_marg : list of d frozen scipy distributions, the input marginals f_j.
    p_tail : probability mass of each GPD tail of the learned marginals.
    mult0 : bandwidth multiplier of the pair copulas selected at the previous iteration
        (None at the first fit).
    """
    def __init__(self, X, w, f_marg, p_tail=0.1, mult0=None):
        self.d = X.shape[1]
        w = np.asarray(w, float)
        n = len(X); perm = np.random.default_rng(n).permutation(n)       # reproducible split
        folds = [perm[: n // 2], perm[n // 2:]]
        wn = w / w.sum()
        self.lam = np.ones(self.d)
        ok = all((w[fo] / w[fo].mean() > 1e-8).sum() >= 10 for fo in folds)
        for j in range(self.d):
            if not ok:                                  # too few points in a half: lam_j = 1
                break
            lg = np.empty(n)
            for a, b in [(0, 1), (1, 0)]:               # learned marginal fitted on one half,
                ga = GKG1D(X[folds[a], j], w[folds[a]], p_tail, 1 - p_tail, 0.0)   # evaluated on the other
                lg[folds[b]] = np.log(np.maximum(ga.pdf(X[folds[b], j]), 1e-300))
            lf = f_marg[j].logpdf(X[:, j])
            self.lam[j] = em_weight(lf, lg, wn)
        self.marg = [DefensiveMarginal(f_marg[j],
                                       GKG1D(X[:, j], w, p_tail, 1 - p_tail, 0.0) if self.lam[j] < 1 else None,
                                       self.lam[j]) for j in range(self.d)]
        self._fit_tll_tree(X, w, mult0)
        self.lam_hat = float(np.mean(self.lam))        # summary for the history

    def _fit_tll_tree(self, X, w, mult0, mmin=0.5, mmax=64.0):
        """Nonparametric copula: one tree of TLL pair copulas (structure selected from the data),
        whose bandwidth multiplier is estimated by held-out weighted likelihood (two halves),
        starting from the value of the previous iteration; kappa is then estimated on the same
        held-out densities (one-dimensional EM)."""
        U = np.clip(self._to_u(X), EPS, 1 - EPS)
        n = len(X); perm = np.random.default_rng(n).permutation(n)
        folds = [perm[: n // 2], perm[n // 2:]]
        def fit(Ua, wa, m):
            ctrl = pv.FitControlsVinecop(family_set=[pv.BicopFamily.tll], weights=wa / wa.mean(), trunc_lvl=1,
                                         nonparametric_method="constant", nonparametric_mult=float(m), num_threads=4)
            return pv.Vinecop.from_data(np.asfortranarray(Ua), controls=ctrl)
        cache = {}
        def heldout(m):
            if m not in cache:
                lc = np.empty(n); sc = 0.0
                for a, b in [(0, 1), (1, 0)]:
                    v = fit(U[folds[a]], w[folds[a]], m)
                    lc[folds[b]] = np.log(np.maximum(v.pdf(np.asfortranarray(U[folds[b]])), 1e-300))
                    wb = w[folds[b]]; sc += np.sum(wb * lc[folds[b]]) / wb.sum() / 2
                cache[m] = (sc, lc)
            return cache[m][0]
        cands = [1.0, 2.0, 4.0, 8.0, 16.0] if mult0 is None else [mult0 / 1.5, mult0, mult0 * 1.5]
        step = 2.0 if mult0 is None else 1.5
        cands = [float(np.clip(c, mmin, mmax)) for c in cands]
        for c in cands: heldout(c)
        while True:                                     # extend the search if the optimum is at the boundary
            best = max(cache, key=lambda m: cache[m][0])
            if best == max(cache) and best * step <= mmax: heldout(best * step)
            elif best == min(cache) and best / step >= mmin: heldout(best / step)
            else: break
        self.mult = max(cache, key=lambda m: cache[m][0])
        self.kappa = em_weight(np.zeros(n), cache[self.mult][1], w / w.sum())   # kappa = weight of independence
        self.vine = fit(U, w, self.mult)
        self.heldout_score = cache[self.mult][0]

    def _to_u(self, X):
        U = np.column_stack([m.cdf(X[:, j]) for j, m in enumerate(self.marg)])
        return np.clip(U, EPS, 1 - EPS)

    def logpdf(self, X):
        U = self._to_u(X)
        c = self.vine.pdf(U)
        out = np.log((1 - self.kappa) * c + self.kappa)          # defensive copula
        for j, m in enumerate(self.marg):
            out = out + np.log(np.maximum(m.pdf(X[:, j]), 1e-300))
        return out

    def sample(self, n, rng):
        U = self.vine.sample(n, seeds=[int(s) for s in rng.integers(1, 2**31, 4)])
        indep = rng.random(n) < self.kappa                 # draws from the independence copula
        U[indep] = rng.random((indep.sum(), self.d))
        U = np.clip(U, EPS, 1 - EPS)
        return np.column_stack([m.ppf(U[:, j]) for j, m in enumerate(self.marg)])
