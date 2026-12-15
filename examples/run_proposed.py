"""Independent runs of the proposed method on one test case.

Usage:
    python examples/run_proposed.py CASE FIRST_SEED LAST_SEED [--N N] [--M M]
    CASE in: fourbranch, student20, duffing, darcy, portfolio

Example (one run, then the 100 runs of the paper):
    python examples/run_proposed.py fourbranch 1 1
    python examples/run_proposed.py fourbranch 1 100

Run s uses numpy.random.default_rng(s). The results are saved after each run in
results/raw/CASE/proposed_N{N}_M{M}_{FIRST}_{LAST}.npz (array `rows`, one row per run:
seed, estimate, estimated cv, calls to G, iterations, time (s), kappa, bandwidth multiplier,
followed by the case-specific diagnostics; array `lams`: final marginal weights lam_j).
An interrupted series resumes where it stopped when the same command is run again, and an
interrupted run resumes at its last completed iteration (checkpoint files).
"""
import os, sys, time, argparse, importlib, warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")
from defensive_nais import nais_ice

ap = argparse.ArgumentParser()
ap.add_argument("case"); ap.add_argument("first", type=int); ap.add_argument("last", type=int)
ap.add_argument("--N", type=int, default=None); ap.add_argument("--M", type=int, default=None)
a = ap.parse_args()
P = importlib.import_module(f"problems.{a.case}")
N = a.N or P.N; M = a.M or P.M
outdir = os.path.join(os.path.dirname(HERE), "results", "raw", a.case)
os.makedirs(os.path.join(outdir, "checkpoints"), exist_ok=True)
out = os.path.join(outdir, f"proposed_N{N}_M{M}_{a.first}_{a.last}.npz")
rows, lams, extra_names = [], [], []
if os.path.exists(out):
    z = np.load(out); rows, lams = list(z["rows"]), list(z["lams"])
done = {int(r[0]) for r in rows}
for s in range(a.first, a.last + 1):
    if s in done:
        continue
    t = time.time()
    ck = os.path.join(outdir, "checkpoints", f"seed{s}_N{N}_M{M}.pkl")
    r = nais_ice(P.G, P.f_logpdf, P.f_sample, P.F_MARG, N=N, M=M, rng=np.random.default_rng(s), checkpoint=ck)
    lam = np.array(r["hist"]["lam_j"][-1]) if r["hist"]["lam_j"] else np.ones(P.d)
    extra = P.diagnostics(r) if hasattr(P, "diagnostics") else {}
    extra_names = list(extra)
    lams.append(lam)
    rows.append([s, r["p"], r["cv"], r["calls"], r["iters"], time.time() - t,
                 r["hist"]["kappa"][-1], r["hist"]["mult"][-1]] + list(extra.values()))
    np.savez(out, rows=np.array(rows), lams=np.array(lams),
             columns=np.array(["seed", "p", "cv", "calls", "iters", "time", "kappa", "mult"] + extra_names))
    if os.path.exists(ck):
        os.remove(ck)
    print(f"seed {s}: p={r['p']:.4e} (ratio {r['p'] / P.P_REF:.3f}) estimated cv={r['cv']:.3f} "
          f"calls={r['calls']} iterations={r['iters']} kappa={r['hist']['kappa'][-1]:.3f} "
          f"mult={r['hist']['mult'][-1]:.2f} learned marginals (lam_j<0.5)={int((lam < 0.5).sum())} "
          + " ".join(f"{k}={v:.4g}" for k, v in extra.items()) + f" time={time.time() - t:.0f}s", flush=True)
print("Done. File:", out)
