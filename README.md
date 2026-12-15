# Defensive nonparametric importance sampling for rare event estimation in high dimension

Code and data accompanying the paper

> J. Beh and J. Morio, *Defensive nonparametric importance sampling for rare event estimation in high
> dimension*, submitted to the Journal of Computational and Graphical Statistics, 2026.

The method estimates a small failure probability p = P(G(X) <= 0) by adaptive importance sampling
within the improved cross-entropy (iCE) scheme. The auxiliary density is written in Sklar form in the
standard Gaussian space: each marginal is a defensive mixture of the input marginal and of a weighted
kernel density estimator with generalized Pareto tails, and the dependence is a one-tree vine of
nonparametric (TLL) pair copulas mixed with the independence copula. All the mixture weights and the
smoothing of the copula are estimated by held-out cross-entropy, so that the user sets no tuning
parameter.

## Contents

```
defensive_nais/          the method (Python package)
  algorithm.py           nais_ice: iCE scheme and final estimate (Algorithm 1 of the paper)
  auxiliary.py           auxiliary density: defensive marginals, TLL tree copula, defensive copula
  marginals.py           weighted GPD-KDE-GPD marginals and defensive marginals
  ice.py                 smoothing parameter of iCE and tempering of the weights
examples/
  problems/              the five test cases of Section 5 (one module each)
  run_proposed.py        independent runs of the proposed method
  run_era.py             independent runs of the comparison methods (ERA codes)
  reference.py           reference values (crude Monte Carlo, or exact for the portfolio)
  summarize.py           statistics reported in Tables 2 to 7
third_party/era/         subset simulation and iCE codes of the ERA Group, TU Munich (MIT license)
results/paper/           the runs reported in the paper (estimates and costs, run by run)
figures/make_figures.py  Figures 1 to 5, from results/paper
```

## Installation

The code is pure Python. It was run with Python 3.13, numpy 2.5, scipy 1.18, pyvinecopulib 1.0.1
and matplotlib 3.11 (Linux, x86-64); any numpy >= 2.0 and scipy >= 1.14 should work.

```bash
git clone <repository URL> && cd defensive-nais
python -m pip install -r requirements.txt
```

The scripts are run from the root of the repository and need no installation of the package.

## Quick start

```python
import warnings
import numpy as np
from scipy.stats import norm
from defensive_nais import nais_ice

warnings.filterwarnings("ignore")           # numpy warnings on zero weights (log(0), overflow): harmless

d = 10
def G(X):                                   # failure if G(x) <= 0
    return 3.5 - X[:, :2].sum(1) / np.sqrt(2)
def f_logpdf(X):                            # standard Gaussian inputs
    return -0.5 * (X ** 2).sum(1) - 0.5 * d * np.log(2 * np.pi)
def f_sample(n, rng):
    return rng.standard_normal((n, d))

r = nais_ice(G, f_logpdf, f_sample, [norm()] * d, N=2000, M=2000, rng=np.random.default_rng(1))
print(r["p"], r["cv"], r["calls"])          # exact value: norm.sf(3.5) = 2.33e-4
```

This takes about 30 seconds.

Problems with dependent or non-Gaussian inputs are first written in the standard Gaussian space by an
isoprobabilistic transformation, as in the heavy-tailed example (`examples/problems/student20.py`).
The constants of Table 1 of the paper are the default values of `nais_ice`; only the sample sizes
`N` and `M` are set for each problem.

## Reproducing the results of the paper

All the commands below are run from the root of the repository. Runs of the proposed method use
`numpy.random.default_rng(seed)` and runs of the ERA codes `numpy.random.seed(seed)`, with seeds 1 to
100. The results are written to `results/raw/CASE/`; an interrupted series resumes where it stopped
when the same command is run again.

| Test case (Section 5) | Table, figure | `CASE` | Proposed method, one run | Comparison methods (`METHOD`) |
|---|---|---|---|---|
| Four-branch series system, d = 2 | Table 2, Fig. 1 | `fourbranch` | ~5 s | `sus gm_k1 gm_k4 vmfnm_k1 vmfnm_k4` |
| Heavy-tailed dependent inputs, d = 20 | Table 3, Fig. 2 | `student20` | ~1 min | `sus gm_k1 vmfnm_k1` |
| Duffing oscillator, d = 100 | Table 4, Fig. 3 | `duffing` | ~40 min | `sus gm_k1 gm_k2 vmfnm_k1 vmfnm_k2` |
| Darcy flow, d = 101 | Table 5, Fig. 4 | `darcy` | ~40 min | `sus gm_k1 vmfnm_k1` |
| Credit portfolio, d = 251 | Table 6, Fig. 5 | `portfolio` | ~40 min | `sus gm_k1 vmfnm_k1` |

Run times are those observed on desktop computers (the copula fits use 4 threads); the 100 runs of a
series are independent and can be split between several processes with the seed arguments.

```bash
python examples/reference.py CASE                      # reference value
python examples/run_proposed.py CASE 1 100             # proposed method, seeds 1 to 100
python examples/run_era.py CASE METHOD 1 100           # comparison method, seeds 1 to 100
python examples/summarize.py CASE                      # statistics of the series in results/raw/CASE
```

For example, Table 2 is obtained with

```bash
python examples/run_proposed.py fourbranch 1 100
for m in sus gm_k1 gm_k4 vmfnm_k1 vmfnm_k4; do python examples/run_era.py fourbranch $m 1 100; done
python examples/summarize.py fourbranch
```

The sample sizes are those of the paper by default (`N`, `M` and `ERA` in each problem module).
Table 7 gathers the variance reduction factors of Tables 2 to 6.

### Runs of the paper and figures

`results/paper/CASE_runs.csv` contains, run by run (seeds 1 to 100), the estimates and the numbers of
calls to G of all the series reported in the paper, with the estimated coefficients of variation when
they are available (the iCE codes of the ERA Group do not return one), and
`results/paper/CASE_mean_lambda.csv` the mean marginal weights shown in the figures (inputs numbered as
in the problem modules; for the credit portfolio, inputs 1 to 250 are the idiosyncratic terms and
input 251 is the common shock).

All the files are raw outputs of the runs, in full precision. For the heavy-tailed, Duffing, Darcy and
credit portfolio cases, the final marginal weights of every run of the proposed method are also given
(`CASE_lambda_per_run.csv`), and `CASE_proposed_diagnostics.csv` gives, run by run, the number of
iterations, the final weight kappa of the independence copula, the bandwidth multiplier of the pair
copulas, the run time and, for the Duffing oscillator, the contributions of the two failure modes to
the estimate. In the coverage of subset simulation, a run whose estimated coefficient of variation is
not defined (one run of the heavy-tailed case) is counted as not covering the reference value.

```bash
python examples/summarize.py CASE --paper    # statistics of the runs of the paper
python figures/make_figures.py               # Figures 1 to 5
```

The fit of the auxiliary density involves many floating-point operations whose rounding depends on
the processor and on the linear algebra library, so that the same seed can give a different run on
another computer; the statistics over 100 runs do not depend on the computer. With the versions
above, the code of this repository reproduces the runs of the four-branch and heavy-tailed cases in
`results/paper` exactly on the computer that produced them, and to about eight significant digits on
another computer that we tested; the runs of the three other cases were computed on other computers.

## Comparison methods

`third_party/era` contains the Python codes of subset simulation and of improved cross-entropy with
Gaussian and von Mises-Fisher-Nakagami mixtures of the Engineering Risk Analysis Group, Technical
University of Munich (<https://www.cee.ed.tum.de/era/software/reliability/>, MIT license), with two
compatibility fixes for numpy >= 2 that are described in `third_party/era/README.md`.

## License

MIT license (see `LICENSE`); the ERA codes keep their own MIT license.
