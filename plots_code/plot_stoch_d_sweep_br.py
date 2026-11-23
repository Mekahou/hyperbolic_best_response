"""stochastic depreciation sweep, best-response gradient.

Reads results/hyperbolic_stochastic/stochastic_policies_dsweep_d<d>_z0_br.csv.
Writes figures/stochastic_d_sweep_br.pdf.
"""

import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hyperbolic_br.config import econ_params

here = os.path.dirname(os.path.abspath(__file__))
results_dir = os.path.join(here, "..", "results", "hyperbolic_stochastic")
figures_dir = os.path.join(here, "..", "figures")

d_values = [0.3, 0.5, 0.7, 0.9]

alpha = econ_params["alpha"]
delta = econ_params["delta"]
beta = econ_params["beta_medium"]


def read_columns(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return {name: np.array([float(r[name]) for r in rows]) for name in rows[0]}


def policy_bundle(d):
    pol = read_columns(os.path.join(results_dir, f"stochastic_policies_dsweep_d{d:g}_z0_br.csv"))
    k = pol["k"]
    seeds = sorted(int(c[2:]) for c in pol if c.startswith("K_") and c != "K_true")
    Kmat = np.array([pol[f"K_{s}"] for s in seeds])
    Rmat = np.array([pol[f"resid_{s}"] for s in seeds])
    return k, Kmat, Rmat


plt.rcParams.update({"font.family": "serif", "figure.dpi": 80, "font.size": 16,
                     "axes.labelsize": 17, "axes.titlesize": 16,
                     "xtick.labelsize": 15, "ytick.labelsize": 15})
os.makedirs(figures_dir, exist_ok=True)

# single-hue ramp, dark = high d, so the curves deepen toward the black dashed d = 1
cmap = plt.get_cmap("Blues")
colors = {d: cmap(0.40 + 0.60 * i / (len(d_values) - 1)) for i, d in enumerate(d_values)}

fig, (ax, axR) = plt.subplots(1, 2, figsize=(14, 5.5))

# d = 1 shown as its closed form (dashed black), K(k, zeta=0) = C k^alpha
k0, _, _ = policy_bundle(d_values[0])
C = alpha * beta * delta / (1.0 - alpha * delta * (1.0 - beta))
ax.plot(k0, C * k0 ** alpha, "k--", lw=1.6, label=r"$d = 1$ (closed form)")

for d in reversed(d_values):   # descending d, so the legend reads 0.9 ... 0.3
    k, Kmat, Rmat = policy_bundle(d)
    for i, row in enumerate(Kmat):
        ax.plot(k, row, color=colors[d], lw=1.1, alpha=0.85,
                label=rf"$d = {d:g}$" if i == 0 else None)
    for j, row in enumerate(Rmat):
        axR.plot(k, np.maximum(row, 1e-16), color=colors[d], lw=0.8, alpha=0.4,
                 label=rf"$d = {d:g}$" if j == 0 else None)

ax.plot(k0, k0, "--", color="0.5", lw=1.2, label="45-degree")
ax.set_xlim(k0.min(), k0.max())
ax.set_ylim(top=0.7)
ax.set_xlabel("$k$")
ax.set_ylabel(r"$\hat{K}(k, \zeta = 0;\theta)$")
ax.set_title(r"Policies: different depreciation rates, $\zeta = 0$")
ax.legend(fontsize=13, loc="upper left")

axR.set_xlim(ax.get_xlim())
axR.set_yscale("log")
axR.set_xlabel("$k$")
axR.set_ylabel(r"$|r(k, \zeta = 0;\theta)|$")
axR.set_title(r"Generalized Euler residuals, $\zeta = 0$")
axR.legend(fontsize=13)

fig.tight_layout()
out = os.path.join(figures_dir, "stochastic_d_sweep_br.pdf")
fig.savefig(out)
plt.close(fig)
print("wrote", os.path.relpath(out))
