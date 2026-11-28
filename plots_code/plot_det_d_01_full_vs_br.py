"""Deterministic, d = 0.1, full gradient vs best-response gradient.

Reads results/hyperbolic_deterministic/deterministic_summary_d_01_full_vs_br.csv and
deterministic_policies_d_01_full_vs_br_{full,br}.csv. Never solves.
Writes figures/deterministic_d_01_full_vs_br.pdf.

No closed form at d = 0.1. The reference is the consensus best-response policy, the
pointwise median of the best-response seeds. A seed succeeds if its max relative
deviation from the reference is below success_tol.
"""

import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

here = os.path.dirname(os.path.abspath(__file__))
results_dir = os.path.join(here, "..", "results", "hyperbolic_deterministic")
figures_dir = os.path.join(here, "..", "figures")

success_tol = 0.05   # max rel deviation from the reference below this = succeeded
eps = 1e-16       # floor for the log scale


def read_columns(path):
    # csv file as {column name: numpy array}
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return {name: np.array([float(r[name]) for r in rows]) for name in rows[0]}


with open(os.path.join(results_dir, "deterministic_summary_d_01_full_vs_br.csv")) as fh:
    summary = list(csv.DictReader(fh))

pols = {g: read_columns(os.path.join(results_dir, f"deterministic_policies_d_01_full_vs_br_{g}.csv"))
        for g in ("full", "br")}

# reference policy, pointwise median of the best-response seeds
br_seeds = sorted(int(r["seed"]) for r in summary if r["gradient"] == "br")
K_ref = np.median(np.array([pols["br"][f"K_{s}"] for s in br_seeds]), axis=0)

plt.rcParams.update({"font.family": "serif", "figure.dpi": 80, "font.size": 16,
                     "axes.labelsize": 22, "axes.titlesize": 16,
                     "xtick.labelsize": 17, "ytick.labelsize": 17})
os.makedirs(figures_dir, exist_ok=True)

fig, axes = plt.subplots(2, 2, figsize=(14, 10.5), sharex=True)
axes[0, 1].sharey(axes[0, 0])   # policies share y
axes[1, 1].sharey(axes[1, 0])   # residuals share y, the point of the bottom row

for col, (gradient, title) in enumerate([("full", "Full gradient"),
                                         ("br", "Best-response gradient")]):
    pol = pols[gradient]
    k = pol["k"]
    a, b = k.min(), k.max()

    seeds = sorted(int(r["seed"]) for r in summary if r["gradient"] == gradient)
    dev = {s: np.max(np.abs(pol[f"K_{s}"] - K_ref) / K_ref) for s in seeds}
    succeeded = {s for s in seeds if dev[s] < success_tol}
    n_succeed, n_all = len(succeeded), len(seeds)
    print(f"{gradient:4s} {n_succeed}/{n_all} succeed, max deviation of the succeeded "
          f"{max([dev[s] for s in succeeded], default=float('nan')):.2e}")

    axP, axR = axes[0, col], axes[1, col]
    for seed in seeds:
        ok = seed in succeeded
        kw = dict(color="tab:blue" if ok else "tab:red", lw=0.9,
                  alpha=0.7 if ok else 0.8, zorder=2 if ok else 3)
        axP.plot(k, pol[f"K_{seed}"], **kw)
        axR.plot(k, np.maximum(pol[f"resid_{seed}"], eps), **kw)
    axP.plot(k, K_ref, "k--", lw=1.8, zorder=4)
    axP.plot(k, k, ":", color="0.5", lw=1.0, zorder=1)
    axP.set_title(f"{title}: {n_succeed}/{n_all} succeed")
    axP.set_xlim(a, b)
    axR.set_yscale("log")
    axR.set_xlabel("$k$")
    axR.set_title("Generalized Euler residuals")

axes[0, 0].set_ylabel(r"$\hat{K}(k;\theta)$")
axes[1, 0].set_ylabel(r"$|r(k;\theta)|$")
axes[0, 0].set_ylim(0.0, 1.35 * b)   # runaways go off the top, reference and 45-line in view
axes[0, 0].legend(handles=[Line2D([], [], color="tab:blue", lw=1.5, label="succeeded"),
                           Line2D([], [], color="tab:red", lw=1.5, label="failed"),
                           Line2D([], [], color="k", ls="--", lw=1.8, label="best-response median"),
                           Line2D([], [], color="0.5", ls=":", lw=1.0, label="45-degree line")],
                  fontsize=13, framealpha=0.9, loc="upper left")
fig.tight_layout()
out = os.path.join(figures_dir, "deterministic_d_01_full_vs_br.pdf")
fig.savefig(out)
print("wrote", os.path.relpath(out))
