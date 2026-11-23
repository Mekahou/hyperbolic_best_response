"""stochastic, d = 1, best-response gradient.

Reads results/hyperbolic_stochastic/stochastic_policies_d_1_{z0,zm,zp}_br.csv.
Writes figures/stochastic_d_1_band_br.pdf     (zeta = 0)
   and figures/stochastic_d_1_zeta_pm_br.pdf  (zeta = +/- 1.5 sigma_zeta).
"""

import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
results_dir = os.path.join(here, "..", "results", "hyperbolic_stochastic")
figures_dir = os.path.join(here, "..", "figures")

labels = {"z0": r"0", "zm": r"-1.5\sigma_\zeta", "zp": r"+1.5\sigma_\zeta"}
names = {"zm": "negative", "zp": "positive"}


def read_columns(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return {name: np.array([float(r[name]) for r in rows]) for name in rows[0]}


def policy_bundle(name):
    # k, closed form, policy matrix, relative-error matrix, residual matrix for one slice
    pol = read_columns(os.path.join(results_dir, f"stochastic_policies_d_1_{name}_br.csv"))
    k = pol["k"]
    K_true = pol["K_true"]
    seeds = sorted(int(c[2:]) for c in pol if c.startswith("K_") and c != "K_true")
    Kmat = np.array([pol[f"K_{s}"] for s in seeds])
    Rmat = np.array([pol[f"resid_{s}"] for s in seeds])
    Emat = np.abs(Kmat - K_true) / K_true
    return k, K_true, Kmat, Emat, Rmat


def plot_policy(ax, k, K_true, Kmat, zlab):
    for i, row in enumerate(Kmat):
        ax.plot(k, row, color="tab:blue", lw=0.9, alpha=0.6,
                label="approximate policies" if i == 0 else None)
    ax.plot(k, K_true, "k--", lw=1.5, label="closed form")
    ax.plot(k, k, "--", color="0.6", lw=1.2, label="45-degree")
    ax.set_xlabel("$k$")
    ax.set_ylabel(rf"$\hat{{K}}(k,\zeta{{=}}{zlab};\theta)$")


def plot_band(ax, k, mat, color, ylab):
    for row in mat:
        ax.plot(k, np.maximum(row, 1e-16), color=color, lw=0.9, alpha=0.6)
    ax.set_yscale("log")
    ax.set_xlabel("$k$")
    ax.set_ylabel(ylab)


plt.rcParams.update({"font.family": "serif", "figure.dpi": 80, "font.size": 16,
                     "axes.labelsize": 17, "axes.titlesize": 16,
                     "xtick.labelsize": 15, "ytick.labelsize": 15})
os.makedirs(figures_dir, exist_ok=True)

# zeta = 0: policy and relative errors on top, Euler residuals across the bottom
k, K_true, Kmat, Emat, Rmat = policy_bundle("z0")
fig, axd = plt.subplot_mosaic([["policy", "relerr"], ["resid", "resid"]], figsize=(14, 10))
plot_policy(axd["policy"], k, K_true, Kmat, labels["z0"])
axd["policy"].set_title("Policy")
axd["policy"].legend(fontsize=13, loc="lower right")
plot_band(axd["relerr"], k, Emat, "tab:blue", "relative errors")
axd["relerr"].set_title(r"Relative errors at $\zeta=0$")
plot_band(axd["resid"], k, Rmat, "tab:gray", r"$|r(k,\zeta{=}0;\theta)|$")
axd["resid"].set_title(r"Generalized Euler residuals at $\zeta=0$")
fig.tight_layout()
out = os.path.join(figures_dir, "stochastic_d_1_band_br.pdf")
fig.savefig(out)
plt.close(fig)
print("wrote", os.path.relpath(out))

# zeta = +/- 1.5 sigma_zeta: columns are the two shock slices, rows policy / rel err / resid
fig, axes = plt.subplots(3, 2, figsize=(14, 15), squeeze=False)
for col, name in enumerate(("zm", "zp")):
    k, K_true, Kmat, Emat, Rmat = policy_bundle(name)
    zlab = labels[name]
    plot_policy(axes[0][col], k, K_true, Kmat, zlab)
    axes[0][col].set_title(rf"Policy, {names[name]} shock: $\zeta = {zlab}$")
    axes[0][col].legend(fontsize=12, loc="lower right")
    plot_band(axes[1][col], k, Emat, "tab:blue", "relative errors")
    axes[1][col].set_title(rf"Relative errors, $\zeta = {zlab}$")
    plot_band(axes[2][col], k, Rmat, "tab:gray", rf"$|r(k,\zeta{{=}}{zlab};\theta)|$")
    axes[2][col].set_title(rf"Generalized Euler residuals, $\zeta = {zlab}$")
fig.tight_layout()
out2 = os.path.join(figures_dir, "stochastic_d_1_zeta_pm_br.pdf")
fig.savefig(out2)
plt.close(fig)
print("wrote", os.path.relpath(out2))
