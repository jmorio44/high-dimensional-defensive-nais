"""Improved cross-entropy scheme with the defensive nonparametric auxiliary density
(Algorithm 1 of the paper). All densities are handled in log scale.

  - iCE scheme (Papaioannou et al. 2019): smoothed indicator Phi(-g/sigma), target coefficient of
    variation delta = 1.5 for the choice of sigma_k and for the stopping test;
  - auxiliary density: defensive marginals lam_j f_j + (1 - lam_j) g_j, with g_j a weighted
    GPD-KDE-GPD density, and a one-tree TLL vine mixed with the independence copula (weight kappa);
  - learning and stopping test on the pooled samples of the last W = 2 iterations, weighted with
    the deterministic mixture of their auxiliary densities;
  - final estimate: the N samples of the last iteration and M new samples, all drawn from the final
    auxiliary density q_{k-1}.
"""
import os, pickle
import numpy as np
from scipy.stats import norm
from scipy.special import logsumexp
from .auxiliary import AuxiliaryDensity
from .ice import ice_sigma, temper_eta


class _InputLaw:                              # q_0 = f
    def __init__(self, f_logpdf, f_sample):
        self.logpdf, self.sample = f_logpdf, f_sample


def _log_mix(qs, ns, X):
    """log of sum_j n_j q_j(x) / sum_j n_j (deterministic mixture)."""
    ns = np.asarray(ns, float)
    return logsumexp(np.stack([np.log(n / ns.sum()) + q.logpdf(X) for n, q in zip(ns, qs)]), axis=0)


def nais_ice(G, f_logpdf, f_sample, f_marg, N=5000, M=10000, kmax=20, rng=None,
             delta=1.5, window=2, ess_min=0.2, p_tail=0.1, verbose=False, checkpoint=None):
    """Estimate p = P(G(X) <= 0) for X with density f.

    Parameters
    ----------
    G : callable, (n, d) array -> (n,) array, performance function (failure if G <= 0).
    f_logpdf : callable, (n, d) array -> (n,) array, log-density of the inputs.
    f_sample : callable, (n, rng) -> (n, d) array, sampler of the inputs.
    f_marg : list of d frozen scipy distributions, the input marginals (independent inputs, e.g.
        standard Gaussian inputs after an isoprobabilistic transformation).
    N : number of samples per iteration.
    M : number of additional samples for the final estimate.
    kmax : maximum number of iterations.
    rng : numpy Generator.
    delta : target coefficient of variation of the iCE scheme.
    window : number of iterations whose samples are pooled for learning and for the stopping test.
    ess_min : weights are tempered when their effective sample size falls below ess_min * n.
    p_tail : probability mass of each GPD tail of the learned marginals.
    checkpoint : optional file; the state is saved after each iteration and an interrupted run
        resumes exactly (same random stream) when called again with the same file.

    Returns
    -------
    dict with keys p (estimate), cv (estimated coefficient of variation), calls (number of calls
    to G), iters (number of iterations), hist (history of sigma, ESS, mean lam_j, kappa, lam_j and
    bandwidth multiplier), and X, g, terms (final samples, their values of G and the terms of the
    final estimate).
    """
    rng = np.random.default_rng() if rng is None else rng
    d = None
    q = _InputLaw(f_logpdf, f_sample)
    sigma_prev = np.inf
    past_X, past_g, past_q = [], [], []
    hist = dict(sigma=[], ess=[], lam=[], kappa=[], lam_j=[], mult=[])
    calls = 0
    k0 = 1
    # resume from a checkpoint (saved after each iteration: exact resumption, same random stream)
    if checkpoint is not None and os.path.exists(checkpoint):
        with open(checkpoint, "rb") as fh:
            st = pickle.load(fh)
        q, sigma_prev, past_X, past_g, past_q, hist, calls = (st[x] for x in
            ["q", "sigma_prev", "past_X", "past_g", "past_q", "hist", "calls"])
        rng.bit_generator.state = st["rng"]
        k0 = st["k"] + 1
        if verbose:
            print(f"  resuming after iteration {st['k']}", flush=True)
    for k in range(k0, kmax + 1):
        X = q.sample(N, rng); g = G(X); calls += N
        d = X.shape[1]
        past_X.append(X); past_g.append(g); past_q.append(q)
        Xw, gw = np.vstack(past_X[-window:]), np.concatenate(past_g[-window:])
        lmix = _log_mix(past_q[-window:], [len(x) for x in past_X[-window:]], Xw)
        lf = f_logpdf(Xw)
        # stopping test (under the current smoothed target, pooled samples)
        if np.isfinite(sigma_prev):
            lphi = norm.logcdf(-gw / sigma_prev)
            lwt = lphi + lf - lmix; wt = np.exp(lwt - lwt.max()); wt /= wt.sum()
            ratio = (gw <= 0) * np.exp(-lphi)
            m_r = np.sum(wt * ratio)
            cv_r = np.sqrt(np.sum(wt * (ratio - m_r) ** 2)) / m_r if m_r > 0 else np.inf
            if cv_r <= delta:
                if verbose:
                    print(f"  it {k}: iCE stopping test passed (sigma={sigma_prev:.4g})", flush=True)
                break
        sigma = ice_sigma(g, sigma_prev, delta)
        lsm = norm.logcdf(-gw / sigma)
        lw = lsm + lf - lmix
        ok = np.isfinite(lw)
        Xe, lw = Xw[ok], lw[ok]
        w = np.exp(lw - lw.max())
        ess = w.sum() ** 2 / (w ** 2).sum()
        eta = 1.0
        if ess < ess_min * len(w):                        # tempering of the weights
            eta = temper_eta(w, ess_min * len(w)); w = w ** eta
        # keep the points that carry 99.9% of the weight, and at least 10 d points
        o = np.argsort(-w); cm = np.cumsum(w[o]) / w.sum()
        sel = o[:max(np.searchsorted(cm, 0.999) + 1, min(len(w), 10 * d))]
        Xe, w = Xe[sel], w[sel]
        gk = AuxiliaryDensity(Xe, w, f_marg, p_tail, mult0=hist["mult"][-1] if hist["mult"] else None)
        hist["mult"].append(gk.mult)
        q = gk
        hist["lam_j"].append(gk.lam.copy())
        sigma_prev = sigma
        for key, v in zip(["sigma", "ess", "lam", "kappa"], [sigma, ess, gk.lam_hat, gk.kappa]):
            hist[key].append(v)
        if verbose:
            print(f"  it {k}: sigma={sigma:.4g}, ESS={ess:.0f}/{len(gw)}, eta={eta:.2f}, "
                  f"mean lam_j {gk.lam.mean():.3f}, {np.sum(gk.lam < 0.5)} learned marginals (lam_j<0.5), "
                  f"TLL bandwidth x{gk.mult:.2f} (score {gk.heldout_score:+.3f}), kappa={gk.kappa:.3f}", flush=True)
        if checkpoint is not None:
            past_X, past_g, past_q = past_X[-window:], past_g[-window:], past_q[-window:]
            with open(checkpoint + ".tmp", "wb") as fh:
                pickle.dump(dict(k=k, q=q, sigma_prev=sigma_prev, past_X=past_X, past_g=past_g, past_q=past_q,
                                 hist=hist, calls=calls, rng=rng.bit_generator.state), fh)
            os.replace(checkpoint + ".tmp", checkpoint)
    # final estimate: samples of the last iteration (drawn from q_{k-1}) + M new samples from q.
    # When the stopping test is passed, q is q_{k-1} and all N + M samples come from it.
    Y = q.sample(M, rng); gy = G(Y); calls += M
    Xp = np.vstack([past_X[-1], Y]); gp = np.concatenate([past_g[-1], gy])
    lmixp = _log_mix([past_q[-1], q], [len(past_X[-1]), M], Xp)
    terms = np.where(gp <= 0, np.exp(f_logpdf(Xp) - lmixp), 0.0)
    p = terms.mean()
    cv = terms.std(ddof=1) / np.sqrt(len(terms)) / p if p > 0 else np.inf
    return dict(p=p, cv=cv, calls=calls, iters=k, hist=hist, X=Xp, g=gp, terms=terms)
