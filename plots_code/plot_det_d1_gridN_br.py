"""Deterministic, d = 1, best-response gradient, training-grid refinement.

Reads results/hyperbolic_deterministic/deterministic_policies_d_1_gridN_<N>_br.csv.
Writes figures/deterministic_d_1_gridN_br.pdf.
One row per grid size, left the policies, right the relative errors against the
closed-form solution. The errors stay flat as the grid is refined.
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

grid_sizes = [15, 150, 300]
eps = 1e-16   # floor for the log scale


def read_columns(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return {name: np.array([float(r[name]) for r in rows]) for name in rows[0]}


plt.rcParams.update({"font.family": "serif", "figure.dpi": 80, "font.size": 16,
                     "axes.labelsize": 22, "axes.titlesize": 16,
                     "xtick.labelsize": 17, "ytick.labelsize": 17})
os.makedirs(figures_dir, exist_ok=True)

nrow = len(grid_sizes)
fig, axes = plt.subplots(nrow, 2, figsize=(14, 4.4 * nrow), sharex=True)
for i in range(1, nrow):
    axes[i, 0].sharey(axes[0, 0])   # policies share y
    axes[i, 1].sharey(axes[0, 1])   # relative errors share y, the point of the figure

for i, num_k in enumerate(grid_sizes):
    pol = read_columns(os.path.join(results_dir, f"deterministic_policies_d_1_gridN_{num_k}_br.csv"))
    k = pol["k"]
    K_true = pol["K_true"]
    seeds = sorted(int(name[2:]) for name in pol if name.startswith("K_") and name != "K_true")

    axP, axR = axes[i, 0], axes[i, 1]
    for seed in seeds:
        axP.plot(k, pol[f"K_{seed}"], color="tab:blue", lw=0.9, alpha=0.7)
        axR.plot(k, np.maximum(pol[f"rel_err_{seed}"], eps), color="tab:blue", lw=0.9, alpha=0.7)
    axP.plot(k, K_true, "k--", lw=1.8, zorder=4)
    axP.plot(k, k, ":", color="0.5", lw=1.0, zorder=1)
    axP.set_xlim(k.min(), k.max())
    axP.set_ylabel(r"$\hat{K}(k;\theta)$")
    axP.set_title(f"Policy, $N = {num_k}$")
    axR.set_yscale("log")
    axR.set_ylabel("relative errors")
    axR.set_title(f"Relative errors, $N = {num_k}$")

axes[-1, 0].set_xlabel("$k$")
axes[-1, 1].set_xlabel("$k$")
axes[0, 0].legend(handles=[Line2D([], [], color="tab:blue", lw=1.5, label="approximate policies"),
                           Line2D([], [], color="k", ls="--", lw=1.8, label="closed form"),
                           Line2D([], [], color="0.5", ls=":", lw=1.0, label="45-degree line")],
                  fontsize=13, framealpha=0.9, loc="upper left")
fig.tight_layout()
out = os.path.join(figures_dir, "deterministic_d_1_gridN_br.pdf")
fig.savefig(out)
print("wrote", os.path.relpath(out))
