"""Reference value of the failure probability of a test case.

Usage:
    python examples/reference.py CASE

fourbranch, student20: crude Monte Carlo with 2e8 samples (a few minutes);
duffing: crude Monte Carlo with 1e8 samples (several hours);
darcy: crude Monte Carlo with 1e9 samples (several hours; see problems/darcy.py to split it);
portfolio: exact value by two-dimensional quadrature (about 30 s).
"""
import os, sys, time, importlib

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
P = importlib.import_module(f"problems.{sys.argv[1]}")
t = time.time()
p, cv, n = P.reference()
print(f"REFERENCE {P.NAME}: p = {p:.5e}" + (f", cv = {cv:.4f}, {n:.1e} samples" if n else " (exact)")
      + f" ({time.time() - t:.0f} s); value used in the paper: {P.P_REF:.5e}")
