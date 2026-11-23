"""Sobolev-regularized cubic splines, deterministic d = 0.1, best-response gradient.

Reads results/hyperbolic_classical/classical_policies_sobolev_n<n>_br.csv and the
neural-network policy results/hyperbolic_deterministic/deterministic_policies_d_01_br.csv.
Writes figures/sobolev_spline_d01_br.pdf: columns are the node counts, the top row the
regularized policies (blue) with the network solution (green), the bottom row the Euler
residuals of each on the test grid.
"""

import csv
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
classical_dir = os.path.join(here, "..", "results", "hyperbolic_classical")
det_dir = os.path.join(here, "..", "results", "hyperbolic_deterministic")
figures_dir = os.path.join(here, "..", "figures")

node_counts = [7, 17, 31, 49]


def read_columns(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return {name: np.array([float(r[name]) for r in rows]) for name in rows[0]}


def seed_matrix(cols, prefix):
    seeds = sorted(int(c[len(prefix):]) for c in cols if c.startswith(prefix)
                   and c != "K_true")
    return np.array([cols[f"{prefix}{s}"] for s in seeds])


# neural-network solution (median policy and residual across its seeds)
# chosen penalty strength per node count, to show in the panel titles
with open(os.path.join(classical_dir, "classical_sobolev_best_mu_br.json")) as fh:
    best_mu = {int(k): v for k, v in json.load(fh).items()}

nn = read_columns(os.path.join(det_dir, "deterministic_policies_d_01_br.csv"))
nn_k = nn["k"]
nn_K = np.median(seed_matrix(nn, "K_"), axis=0)
nn_R = np.median(seed_matrix(nn, "resid_"), axis=0)

plt.rcParams.update({"font.family": "serif", "figure.dpi": 80, "font.size": 14,
                     "axes.labelsize": 20, "axes.titlesize": 15,
                     "xtick.labelsize": 13, "ytick.labelsize": 13})
os.makedirs(figures_dir, exist_ok=True)

fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True)
for col, n in enumerate(node_counts):
    pol = read_columns(os.path.join(classical_dir, f"classical_policies_sobolev_n{n}_br.csv"))
    k = pol["k"]
    Kmat = seed_matrix(pol, "K_")
    Rmat = seed_matrix(pol, "resid_")

    axP = axes[0, col]
    for i, row in enumerate(Kmat):
        axP.plot(k, row, color="tab:blue", lw=1.0, alpha=0.7,
                 label="regularized spline" if i == 0 else None)
    axP.plot(nn_k, nn_K, color="tab:green", lw=1.8, ls="-.", label="neural network")
    axP.plot(k, k, "--", color="0.5", lw=1.0, label="45-degree")
    axP.set_title(rf"{n} nodes ($\mu = {best_mu[n]:g}$)")
    axP.set_xlim(k.min(), k.max())
    axP.set_ylim(0.0, 1.2 * float(k.max()))

    axR = axes[1, col]
    for row in Rmat:
        axR.plot(k, np.maximum(row, 1e-16), color="tab:blue", lw=1.0, alpha=0.7)
    axR.plot(nn_k, np.maximum(nn_R, 1e-16), color="tab:green", lw=1.8, ls="-.")
    axR.set_yscale("log")
    axR.set_xlabel("$k$")
    axR.set_xlim(k.min(), k.max())

axes[0, 0].set_ylabel(r"$\hat{K}(k;\theta)$")
axes[1, 0].set_ylabel(r"$|r(k;\theta)|$")
axes[0, 0].legend(fontsize=10, loc="upper left")
fig.tight_layout()
out = os.path.join(figures_dir, "sobolev_spline_d01_br.pdf")
fig.savefig(out)
plt.close(fig)
print("wrote", os.path.relpath(out))
