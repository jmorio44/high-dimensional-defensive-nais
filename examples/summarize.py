"""Summary statistics of a series of runs, as reported in the tables of the paper.

Usage:
    python examples/summarize.py CASE            # runs of results/raw/CASE (produced by run_*.py)
    python examples/summarize.py CASE --paper    # runs of the paper, results/paper/CASE_runs.csv

For each method: number of runs and of failed runs, relative bias of the mean estimate with its 95%
confidence interval (without the uncertainty of the reference value), empirical coefficient of
variation cv, mean estimated coefficient of variation, coverage of the nominal 95% confidence
intervals p_hat (1 +/- 1.96 cv_hat), mean number of calls N_G, coefficient of variation of crude
Monte Carlo at the same cost cv_MC = sqrt((1 - p) / (N_G p)) and variance reduction factor
nu = (cv_MC / cv)^2. The iCE codes of the ERA Group return no estimated coefficient of variation,
so that the mean estimated cv and the coverage of these methods are shown as nan; a run of subset
simulation whose estimated cv is not defined is counted as not covering the reference value.
"""
import os, sys, csv, glob, argparse, importlib, warnings
import numpy as np
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("case"); ap.add_argument("--paper", action="store_true")
a = ap.parse_args()
P = importlib.import_module(f"problems.{a.case}")
ref = P.P_REF

series = {}
if a.paper:
    with open(os.path.join(ROOT, "results", "paper", f"{a.case}_runs.csv")) as fh:
        for row in csv.DictReader(fh):
            key = f"{row['method']} (N={row['N']})"
            series.setdefault(key, []).append([float(row[c]) if row[c] != "" else np.nan
                                               for c in ("p_hat", "cv_hat", "calls")])
    series = {k: np.array(v) for k, v in series.items()}
else:
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "raw", a.case, "*.npz"))):
        r = np.load(f)["rows"]
        series[os.path.basename(f)[:-4]] = r[:, [1, 2, 3]]

print(f"{P.NAME}: reference p = {ref:.5e}")
for name, r in series.items():
    p, cv_hat, calls = r[:, 0], r[:, 1], r[:, 2]
    ok = np.isfinite(p); pk = p[ok]; n = len(pk)
    print(f"\n== {name}: {len(p)} runs, {(~ok).sum()} failed")
    if n < 2:
        continue
    cv = pk.std(ddof=1) / pk.mean()
    bias = pk.mean() / ref - 1; half = 1.96 * pk.std(ddof=1) / np.sqrt(n) / ref
    NG = np.nanmean(calls)
    cv_mc = np.sqrt((1 - ref) / (NG * ref)) if np.isfinite(NG) else np.nan
    has_cv = np.isfinite(cv_hat[ok]); n_no_cv = int((~has_cv).sum())
    # runs without an estimated cv (e.g. NaN returned by the code) are counted as not covering p
    cover = (np.sum(np.abs(p[ok][has_cv] - ref) <= 1.96 * cv_hat[ok][has_cv] * p[ok][has_cv]) / n) if has_cv.any() else np.nan
    if pk.mean() < 1e-3 * ref:      # estimates collapsed to (almost) zero: cv and nu are meaningless
        print(f"relative bias = {100 * bias:+.1f}%: all the estimates are far below the reference (the method fails)")
        continue
    print(f"relative bias = {100 * bias:+.1f}% +/- {100 * half:.1f}%   empirical cv = {100 * cv:.1f}%   "
          f"mean estimated cv = {100 * np.nanmean(cv_hat):.1f}%   coverage = {100 * cover:.0f}%"
          + (f" ({n_no_cv} run(s) without estimated cv, counted as not covering)" if has_cv.any() and n_no_cv else ""))
    print(f"N_G = {NG:.0f}   cv_MC = {100 * cv_mc:.1f}%   nu = {(cv_mc / cv) ** 2:.3g}   "
          f"estimates / p: min {pk.min() / ref:.3g}, median {np.median(pk) / ref:.3g}, max {pk.max() / ref:.3g}")
