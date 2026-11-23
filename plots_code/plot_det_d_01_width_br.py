"""Deterministic, d = 0.1, best-response gradient, width sweep.

Reads results/hyperbolic_deterministic/deterministic_policies_d_01_width_<w>_br.csv.
Writes figures/deterministic_d_01_width_br.pdf.
"""

import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
results_dir = os.path.join(here, "..", "results", "hyperbolic_deterministic")
figures_dir = os.path.join(here, "..", "figures")

widths = [32, 64, 128]


def read_columns(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return {name: np.array([float(r[name]) for r in rows]) for name in rows[0]}


def median_crossing(k, K_med):
    g = K_med - k
    for i in range(len(g) - 1):
        if g[i] > 0 and g[i + 1] <= 0:
            return float(k[i] + g[i] / (g[i] - g[i + 1]) * (k[i + 1] - k[i]))
    return None


def n_params(width):
    # two hidden layers, one input: 2w + (w^2 + w) + (w + 1)
    return width ** 2 + 4 * width + 1


plt.rcParams.update({"font.family": "serif", "figure.dpi": 80, "font.size": 13,
                     "axes.labelsize": 16, "axes.titlesize": 14,
                     "xtick.labelsize": 12, "ytick.labelsize": 12})
os.makedirs(figures_dir, exist_ok=True)

ncol = len(widths)
fig, axes = plt.subplots(2, ncol, figsize=(3.6 * ncol, 6.4), sharex=True, sharey="row",
                         gridspec_kw={"height_ratios": [1.35, 1]})

for j, w in enumerate(widths):
    pol = read_columns(os.path.join(results_dir, f"deterministic_policies_d_01_width_{w}_br.csv"))
    k = pol["k"]
    seeds = sorted(int(name[2:]) for name in pol if name.startswith("K_") and name != "K_true")
    Kmat = np.array([pol[f"K_{s}"] for s in seeds])
    Rmat = np.array([pol[f"resid_{s}"] for s in seeds])

    axL, axR = axes[0, j], axes[1, j]
    for i, row in enumerate(Kmat):
        axL.plot(k, row, color="tab:blue", lw=0.9, alpha=0.6,
                 label="approximate policies" if i == 0 else None)
    axL.plot(k, k, "--", color="0.6", lw=1.2, label="45-degree line")
    axL.set_title(f"width {w}  ({n_params(w):,} parameters)")
    axL.set_xlim(k.min(), k.max())

    for row in Rmat:
        axR.plot(k, np.maximum(row, 1e-16), color="tab:gray", lw=0.9, alpha=0.6)
    axR.set_yscale("log")
    axR.set_xlabel("$k$")

    kstar = median_crossing(k, np.median(Kmat, axis=0))
    if kstar is not None:
        zlo, zhi = 0.85 * kstar, 1.25 * kstar
        m = (k >= zlo) & (k <= zhi)
        axins = axL.inset_axes([0.13, 0.56, 0.38, 0.40])
        for row in Kmat:
            axins.plot(k, row, color="tab:blue", lw=0.8, alpha=0.6)
        axins.plot(k, k, "--", color="0.6", lw=1.2)
        axins.set_xlim(zlo, zhi)
        yv = np.concatenate([Kmat.min(axis=0)[m], Kmat.max(axis=0)[m], k[m]])
        axins.set_ylim(float(yv.min()), float(yv.max()))
        axins.tick_params(labelsize=8)
        axL.indicate_inset_zoom(axins, edgecolor="0.5")

axes[0, 0].set_ylabel(r"$\hat{K}(k;\theta)$")
axes[1, 0].set_ylabel(r"$|r(k;\theta)|$")
axes[0, 0].legend(fontsize=10, loc="lower right")
fig.tight_layout()
out = os.path.join(figures_dir, "deterministic_d_01_width_br.pdf")
fig.savefig(out)
print("wrote", os.path.relpath(out))
