"""Independent runs of the comparison methods (ERA codes, TU Munich) on one test case, in the
standard Gaussian space.

Usage:
    python examples/run_era.py CASE METHOD FIRST_SEED LAST_SEED [--N N]
    METHOD in: sus, gm_k1, gm_k2, gm_k4, vmfnm_k1, vmfnm_k2, vmfnm_k4
      sus      : subset simulation with adaptive conditional sampling, p0 = 0.1
      gm_kK    : improved cross-entropy with a Gaussian mixture of K components
      vmfnm_kK : improved cross-entropy with a von Mises-Fisher-Nakagami mixture of K components
    N: samples per level; default: the value used in the paper (ERA dictionary of the case).

Run s uses numpy.random.seed(s). The iCE codes are run with delta = 2.5 (value of the ERA examples)
and at most 100 levels. For subset simulation, the number of calls is the algorithmic cost
N + (m - 1) N (1 - p0) for m levels. Results in results/raw/CASE/era_METHOD_N{N}_{FIRST}_{LAST}.npz
(array `rows`: seed, estimate, estimated cv (SuS only), calls, levels, time (s)); a run that fails
inside the ERA code is recorded with NaN.
"""
import os, sys, io, time, argparse, contextlib, importlib, warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "third_party", "era"))
warnings.filterwarnings("ignore")
from ERADist import ERADist
from ERANataf import ERANataf
from SuS import SuS
from iCE_GM import iCE_GM
from iCE_vMFNM import iCE_vMFNM

ap = argparse.ArgumentParser()
ap.add_argument("case"); ap.add_argument("method"); ap.add_argument("first", type=int); ap.add_argument("last", type=int)
ap.add_argument("--N", type=int, default=None)
a = ap.parse_args()
P = importlib.import_module(f"problems.{a.case}")
N = a.N or P.ERA[a.method]
DELTA, P0, MAX_LEVELS = 2.5, 0.1, 100


def g_std(U):                     # returns a scalar for a single point (needed by SuS.py with numpy >= 2)
    out = P.G_STD(np.atleast_2d(U))
    return out[0] if out.size == 1 else out


distr = ERANataf([ERADist("standardnormal", "PAR", np.nan) for _ in range(P.d)], np.eye(P.d))
outdir = os.path.join(ROOT, "results", "raw", a.case); os.makedirs(outdir, exist_ok=True)
out = os.path.join(outdir, f"era_{a.method}_N{N}_{a.first}_{a.last}.npz")
rows = list(np.load(out)["rows"]) if os.path.exists(out) else []
done = {int(r[0]) for r in rows}
for s in range(a.first, a.last + 1):
    if s in done:
        continue
    np.random.seed(s); t = time.time()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            if a.method == "sus":
                Pf, cv, b, *_ = SuS(N, P0, g_std, distr, 0, 0)
                m = len(b); calls = N + (m - 1) * int(N * (1 - P0))
            else:
                k = int(a.method.split("_k")[1])
                fn = iCE_GM if a.method.startswith("gm") else iCE_vMFNM
                Pf, lv, calls, *_ = fn(N, P0, g_std, distr, MAX_LEVELS, DELTA, k, 0, 0)
                cv = np.nan; m = lv + 1
    except Exception as e:        # failure inside the ERA code: recorded, the series goes on
        Pf, cv, calls, m = np.nan, np.nan, np.nan, -1
        print(f"{a.method} seed {s}: FAILED ({type(e).__name__}: {e})", flush=True)
    rows.append([s, Pf, cv, calls, m, time.time() - t])
    np.savez(out, rows=np.array(rows), columns=np.array(["seed", "p", "cv", "calls", "levels", "time"]))
    print(f"{a.method} seed {s}: p={Pf:.4e} (ratio {Pf / P.P_REF:.3f}) calls={calls} levels={m} "
          f"time={time.time() - t:.0f}s", flush=True)
print("Done. File:", out)
