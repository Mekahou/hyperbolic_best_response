"""Cubic splines, deterministic d = 0.1, best-response gradient.

Reads results/hyperbolic_classical/classical_policies_spline_n<n>_br.csv.
Writes figures/classical_spline_d01_br.pdf, a 2x2 grid of policy panels, one per node
count, all seeds, showing the oscillation of the plain spline.
"""

import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
results_dir = os.path.join(here, "..", "results", "hyperbolic_classical")
figures_dir = os.path.join(here, "..", "figures")

node_counts = [7, 17, 31, 49]


def read_columns(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return {name: np.array([float(r[name]) for r in rows]) for name in rows[0]}


plt.rcParams.update({"font.family": "serif", "figure.dpi": 80, "font.size": 14,
                     "axes.labelsize": 15, "axes.titlesize": 14,
                     "xtick.labelsize": 12, "ytick.labelsize": 12})
os.makedirs(figures_dir, exist_ok=True)

# sharey='row' lets each row autoscale to its own data: the low-node panels stay near
# the diagonal while the oscillating high-node panels show their full swing, as in the
# reference figure. No forced y-limit, so nothing is clipped.
fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True, sharey="row")
shades = plt.get_cmap("Blues")(np.linspace(0.45, 0.95, 5))   # one shade per seed
for ax, n in zip(axes.ravel(), node_counts):
    pol = read_columns(os.path.join(results_dir, f"classical_policies_spline_n{n}_br.csv"))
    k = pol["k"]
    seeds = sorted(int(c[2:]) for c in pol if c.startswith("K_") and c != "K_true")
    for i, s in enumerate(seeds):
        ax.plot(k, pol[f"K_{s}"], color=shades[i % len(shades)], lw=1.1, alpha=0.9,
                label=f"seed {s}" if ax is axes[0, 0] else None)
    ax.plot(k, k, "--", color="0.5", lw=1.2, label="45-degree" if ax is axes[0, 0] else None)
    ax.set_title(f"{n} nodes")
    ax.set_xlim(k.min(), k.max())
for ax in axes[1, :]:
    ax.set_xlabel("$k$")
for ax in axes[:, 0]:
    ax.set_ylabel(r"$\hat{K}(k;\theta)$")
axes[0, 0].legend(fontsize=11, loc="upper left")
fig.tight_layout()
out = os.path.join(figures_dir, "classical_spline_d01_br.pdf")
fig.savefig(out)
plt.close(fig)
print("wrote", os.path.relpath(out))
