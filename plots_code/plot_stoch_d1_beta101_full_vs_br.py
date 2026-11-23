"""Stochastic, d = 1, beta = 1.1 (future bias), full gradient vs best-response gradient.

Policies and residuals at the shock slice zeta = 0. Success counts use all three slices.
Reads results/hyperbolic_stochastic/stochastic_summary_d_1_beta101_full_vs_br.csv and
stochastic_policies_d_1_beta101_z0_{full,br}.csv. Never solves.
Writes figures/stochastic_d_1_beta101_full_vs_br.pdf.
"""

import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

here = os.path.dirname(os.path.abspath(__file__))
results_dir = os.path.join(here, "..", "results", "hyperbolic_stochastic")
figures_dir = os.path.join(here, "..", "figures")

success_tol = 0.05   # max rel err below this = succeeded
eps = 1e-16       # floor for the log scale


def read_columns(path):
    # csv file as {column name: numpy array}
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return {name: np.array([float(r[name]) for r in rows]) for name in rows[0]}


with open(os.path.join(results_dir, "stochastic_summary_d_1_beta101_full_vs_br.csv")) as fh:
    summary = list(csv.DictReader(fh))

plt.rcParams.update({"font.family": "serif", "figure.dpi": 80, "font.size": 16,
                     "axes.labelsize": 22, "axes.titlesize": 16,
                     "xtick.labelsize": 17, "ytick.labelsize": 17})
os.makedirs(figures_dir, exist_ok=True)

fig, axes = plt.subplots(2, 2, figsize=(14, 10.5), sharex=True)
axes[0, 1].sharey(axes[0, 0])   # policies share y
axes[1, 1].sharey(axes[1, 0])   # residuals share y, the point of the bottom row

for col, (gradient, title) in enumerate([("full", "Full gradient"),
                                         ("br", "Best-response gradient")]):
    pol = read_columns(os.path.join(results_dir, f"stochastic_policies_d_1_beta101_z0_{gradient}.csv"))
    k = pol["k"]
    K_true = pol["K_true"]
    a, b = k.min(), k.max()

    rows = [r for r in summary if r["gradient"] == gradient]
    seeds = sorted(int(r["seed"]) for r in rows)
    succeeded = {int(r["seed"]) for r in rows if float(r["k_rel_err_max"]) < success_tol}
    n_succeed, n_all = len(succeeded), len(seeds)

    axP, axR = axes[0, col], axes[1, col]
    for seed in seeds:
        ok = seed in succeeded
        kw = dict(color="tab:blue" if ok else "tab:red", lw=0.9,
                  alpha=0.7 if ok else 0.8, zorder=2 if ok else 3)
        axP.plot(k, pol[f"K_{seed}"], **kw)
        axR.plot(k, np.maximum(pol[f"resid_{seed}"], eps), **kw)
    axP.plot(k, K_true, "k--", lw=1.8, zorder=4)
    axP.plot(k, k, ":", color="0.5", lw=1.0, zorder=1)
    axP.set_title(f"{title}: {n_succeed}/{n_all} succeed")
    axP.set_xlim(a, b)
    axR.set_yscale("log")
    axR.set_xlabel("$k$")
    axR.set_title(r"Generalized Euler residuals, $\zeta = 0$")

axes[0, 0].set_ylabel(r"$\hat{K}(k,0;\theta)$")
axes[1, 0].set_ylabel(r"$|r(k,0;\theta)|$")
axes[0, 0].set_ylim(0.0, 1.35 * b)   # runaways go off the top, closed form and 45-line in view
axes[0, 0].legend(handles=[Line2D([], [], color="tab:blue", lw=1.5, label="succeeded"),
                           Line2D([], [], color="tab:red", lw=1.5, label="failed"),
                           Line2D([], [], color="k", ls="--", lw=1.8, label="closed form"),
                           Line2D([], [], color="0.5", ls=":", lw=1.0, label="45-degree line")],
                  fontsize=13, framealpha=0.9, loc="upper left")
fig.tight_layout()
out = os.path.join(figures_dir, "stochastic_d_1_beta101_full_vs_br.pdf")
fig.savefig(out)
print("wrote", os.path.relpath(out))
