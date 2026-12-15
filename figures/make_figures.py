"""Figures 1 to 5 of the paper, from the runs stored in results/paper.

Usage:
    python figures/make_figures.py

Panel (a) of Figure 1 (four-branch system) shows the final auxiliary density of the run with seed 1,
which is recomputed here (a few seconds). The figures are written to figures/*.pdf.
"""
import os, sys, csv, pickle, tempfile, warnings
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "examples"))
warnings.filterwarnings("ignore")
from defensive_nais import nais_ice
from problems import fourbranch, student20, duffing, darcy, portfolio

RES = os.path.join(ROOT, "results", "paper")
plt.rcParams.update({"font.size": 9, "font.family": "serif"})


def runs(case):
    """{method: array of the estimates, in the order of the seeds}"""
    out = {}
    with open(os.path.join(RES, f"{case}_runs.csv")) as fh:
        for row in csv.DictReader(fh):
            out.setdefault(row["method"], []).append(float(row["p_hat"]) if row["p_hat"] else np.nan)
    return {k: np.array(v) for k, v in out.items()}


def mean_lambda(case):
    return np.loadtxt(os.path.join(RES, f"{case}_mean_lambda.csv"), delimiter=",", skiprows=1)[:, 1]


# ---- Figure 1: four-branch series system ---------------------------------------------------
P = fourbranch
with tempfile.TemporaryDirectory() as tmp:
    ck = os.path.join(tmp, "ck.pkl")
    r = nais_ice(P.G, P.f_logpdf, P.f_sample, P.F_MARG, N=P.N, M=P.M, rng=np.random.default_rng(1), checkpoint=ck)
    q = pickle.load(open(ck, "rb"))["q"]       # final auxiliary density (last saved iteration)
ests = runs("fourbranch")["proposed"]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.15, 1]})
g = np.linspace(-6, 6, 400); A, B = np.meshgrid(g, g); X = np.column_stack([A.ravel(), B.ravel()])
a = ax[0]
a.contourf(A, B, np.exp(q.logpdf(X)).reshape(A.shape), levels=12, cmap="Blues")
a.contour(A, B, P.G(X).reshape(A.shape), levels=[0], colors="k", linewidths=1.0)
a.contour(A, B, np.exp(P.f_logpdf(X)).reshape(A.shape), levels=[1e-4, 1e-2], colors="0.5", linestyles="dotted", linewidths=0.7)
Y = q.sample(400, np.random.default_rng(7)); fail = P.G(Y) <= 0
a.scatter(Y[~fail, 0], Y[~fail, 1], s=3, c="0.35", lw=0, label="draws, safe")
a.scatter(Y[fail, 0], Y[fail, 1], s=3, c="C3", lw=0, label="draws, failure")
a.set_xlabel("$x_1$"); a.set_ylabel("$x_2$"); a.set_aspect("equal"); a.set_xlim(-6, 6); a.set_ylim(-6, 6)
a.set_title("(a) final auxiliary density (seed 1)"); a.legend(loc="lower left", fontsize=7, markerscale=3, framealpha=0.9)
b = ax[1]
b.hist(ests / P.P_REF, bins=16, color="C0", alpha=0.8, edgecolor="white")
b.axvline(1.0, color="k", lw=1); b.axvline(np.mean(ests) / P.P_REF, color="C3", lw=1, ls="--", label="mean of the estimates")
b.set_xlabel(r"$\widehat{p} / p$"); b.set_ylabel("number of runs"); b.set_title("(b) 100 independent runs"); b.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_fourbranch.pdf")); plt.close(fig)

# ---- Figure 2: heavy-tailed dependent inputs, d = 20 ----------------------------------------
P = student20; E = runs("student20")
lam = np.loadtxt(os.path.join(RES, "student20_lambda_per_run.csv"), delimiter=",", skiprows=1)
s = P.L.sum(0)                    # weight of u_j in Y_1 + ... + Y_20 (column sums of the Cholesky factor)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1))
a = ax[0]; j = np.arange(1, 21)
a.fill_between(j, np.quantile(lam, .1, 0), np.quantile(lam, .9, 0), color="C0", alpha=0.25, lw=0, label="10%–90% over the runs")
a.plot(j, lam.mean(0), "o-", color="C0", ms=3.5, label=r"mean of $\lambda_j$")
a2 = a.twinx(); a2.plot(j, s, "s--", color="C3", ms=3, lw=0.9)
a2.set_ylabel(r"weight of $u_j$ in $Y_1+\cdots+Y_{20}$", color="C3"); a2.tick_params(axis="y", colors="C3")
a.set_xlabel(r"standard input $j$"); a.set_ylabel(r"marginal weight $\lambda_j$"); a.set_ylim(-0.02, 1.02); a.set_xticks([1, 5, 10, 15, 20])
a.legend(loc="upper left", frameon=False, fontsize=8); a.set_title("(a)", loc="left")
b = ax[1]
b.boxplot([E[m] / P.P_REF for m in ["proposed", "sus", "gm_k1", "vmfnm_k1"]], whis=(0, 100), widths=0.55, medianprops=dict(color="k"))
b.set_xticks([1, 2, 3, 4], ["proposed", "SuS", "iCE-GM", "iCE-\nvMFNM"])
b.axhline(1, color="0.4", lw=0.8, ls=":"); b.set_ylabel(r"$\widehat{p}/p$"); b.set_title("(b)", loc="left")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_student20.pdf")); plt.close(fig)

# ---- Figure 3: Duffing oscillator, d = 100 ---------------------------------------------------
P = duffing; E = runs("duffing"); lam = mean_lambda("duffing")
w = 0.3 * np.pi * np.arange(50)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1))
a = ax[0]
a.plot(w, lam[:50], "o-", color="C0", ms=3, lw=0.9, label=r"$x_i$ (cosine)")
a.plot(w[1:], lam[51:], "s-", color="C1", ms=3, lw=0.9, label=r"$x_{50+i}$ (sine)")
a.axvline(2 * np.pi, color="C3", lw=0.9, ls="--"); a.text(2 * np.pi + 0.8, 0.93, r"$\omega_0$", color="C3")
a.set_xlabel(r"pulsation $\omega_i$ (rad/s)"); a.set_ylabel(r"mean marginal weight $\lambda_j$")
a.set_ylim(-0.02, 1.02); a.legend(loc="lower right", frameon=False, fontsize=8); a.set_title("(a)", loc="left")
b = ax[1]
b.boxplot([E[m] / P.P_REF for m in ["proposed", "sus", "vmfnm_k1", "vmfnm_k2"]], whis=(0, 100), widths=0.55, medianprops=dict(color="k"))
b.set_xticks([1, 2, 3, 4], ["proposed", "SuS", "iCE-vMFNM\n$k=1$", "iCE-vMFNM\n$k=2$"], fontsize=7.5)
b.axhline(1, color="0.4", lw=0.8, ls=":"); b.axhline(P.P_UP / P.P_REF, color="C3", lw=0.8, ls="--")
b.text(4.45, P.P_UP / P.P_REF - 0.13, "upper\nmode\nonly", color="C3", fontsize=7, ha="right", va="top")
b.set_ylabel(r"$\widehat{p}/p$"); b.set_title("(b)", loc="left")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_duffing.pdf")); plt.close(fig)

# ---- Figure 4: Darcy flow, d = 101 -----------------------------------------------------------
P = darcy; E = runs("darcy"); lam = mean_lambda("darcy")
theta = np.array([t[0] for t in P.kl_exp(100)])
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1.3, 1]))
a = ax[0]; j = np.arange(1, 102)
a.semilogx(j[1:], lam[1:], "o-", color="C0", ms=2.5, lw=0.9, label=r"mean $\lambda_j$, KL coefficients")
a.semilogx([1], [lam[0]], "D", color="C3", ms=5, label=r"mean $\lambda_1$, boundary flux")
a.semilogx(j[1:], theta / theta[0], "--", color="0.45", lw=0.9, label=r"KL eigenvalue $\theta_{j-1}/\theta_1$")
a.set_xlabel(r"standard input $j$"); a.set_ylabel("value"); a.set_ylim(-0.02, 1.02)
a.legend(loc="center right", frameon=False, fontsize=7.5); a.set_title("(a)", loc="left")
b = ax[1]
b.boxplot([E[m] / P.P_REF for m in ["proposed", "sus", "vmfnm_k1"]], whis=(0, 100), widths=0.5, medianprops=dict(color="k"))
b.set_xticks([1, 2, 3], ["proposed", "SuS", "iCE-vMFNM"])
b.axhline(1, color="0.4", lw=0.8, ls=":"); b.set_ylabel(r"$\widehat{p}/p$"); b.set_title("(b)", loc="left")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_darcy.pdf")); plt.close(fig)

# ---- Figure 5: credit portfolio, d = 251 -----------------------------------------------------
P = portfolio; E = runs("portfolio"); lam = mean_lambda("portfolio")
lev = np.loadtxt(os.path.join(RES, "portfolio_sus_levels.csv"), delimiter=",", skiprows=1)[:, 1]
sus = E["sus"]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1.35, 1]))
a = ax[0]; j = np.arange(1, 251)
a.plot(j, lam[:250], "-", color="C0", lw=0.9, label=r"$\varepsilon_j$, $j = 1, \dots, 250$")
a.plot([256], [lam[250]], "D", color="C3", ms=5, label=r"common shock $\xi$")
a.set_xlabel(r"standard input $j$"); a.set_ylabel(r"mean marginal weight $\lambda_j$")
a.set_ylim(-0.02, 1.02); a.set_xlim(-5, 262); a.legend(loc="upper left", frameon=False, fontsize=8); a.set_title("(a)", loc="left")
b = ax[1]; r5 = sus[lev == 5] / P.P_REF; r6 = sus[lev == 6] / P.P_REF
b.boxplot([E["proposed"] / P.P_REF, sus / P.P_REF], whis=(0, 100), widths=0.5, medianprops=dict(color="k"))
rng = np.random.default_rng(0)
b.plot(2.38 + 0.05 * rng.standard_normal(len(r5)), r5, "o", ms=2.5, color="C2", label="SuS, 5 levels")
b.plot(2.38 + 0.05 * rng.standard_normal(len(r6)), r6, "o", ms=2.5, color="C1", label="SuS, 6 levels")
b.set_xticks([1, 2], ["proposed", "SuS"]); b.set_xlim(0.5, 2.65)
b.axhline(1, color="0.4", lw=0.8, ls=":"); b.set_ylabel(r"$\widehat{p}/p$"); b.set_title("(b)", loc="left")
b.legend(loc="upper right", frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_portfolio.pdf")); plt.close(fig)
print("Figures written to", HERE)
