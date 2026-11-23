"""stochastic, d = 0.1, best-response gradient.

Reads results/hyperbolic_stochastic/stochastic_policies_d_01_{z0,zm,zp}_br.csv.
Writes figures/stochastic_d_01_band_br.pdf     (zeta = 0)
   and figures/stochastic_d_01_zeta_pm_br.pdf  (zeta = +/- 1.5 sigma_zeta).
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
    # k, policy matrix, residual matrix for one slice (no closed form at d = 0.1)
    pol = read_columns(os.path.join(results_dir, f"stochastic_policies_d_01_{name}_br.csv"))
    k = pol["k"]
    seeds = sorted(int(c[2:]) for c in pol if c.startswith("K_") and c != "K_true")
    Kmat = np.array([pol[f"K_{s}"] for s in seeds])
    Rmat = np.array([pol[f"resid_{s}"] for s in seeds])
    return k, Kmat, Rmat


def median_crossing(k, K_med):
    # first k where the median policy crosses the 45-degree line from above
    g = K_med - k
    for i in range(len(g) - 1):
        if g[i] > 0 and g[i + 1] <= 0:
            return float(k[i] + g[i] / (g[i] - g[i + 1]) * (k[i + 1] - k[i]))
    return None


def plot_policy(ax, k, Kmat, zlab):
    for i, row in enumerate(Kmat):
        ax.plot(k, row, color="tab:blue", lw=0.9, alpha=0.6,
                label="approximate policies" if i == 0 else None)
    ax.plot(k, k, "--", color="0.6", lw=1.2, label="45-degree")
    ax.set_xlabel("$k$")
    ax.set_ylabel(rf"$\hat{{K}}(k,\zeta{{=}}{zlab};\theta)$")
    ax.set_xlim(k.min(), k.max())


def plot_resid(ax, k, Rmat, zlab):
    for row in Rmat:
        ax.plot(k, np.maximum(row, 1e-16), color="tab:gray", lw=0.9, alpha=0.6)
    ax.set_yscale("log")
    ax.set_xlabel("$k$")
    ax.set_ylabel(rf"$|r(k,\zeta{{=}}{zlab};\theta)|$")
    ax.set_xlim(k.min(), k.max())


def add_inset(ax, k, Kmat, labelsize):
    # zoom inset at the 45-degree crossing of the median policy
    kstar = median_crossing(k, np.median(Kmat, axis=0))
    if kstar is None:
        return
    zlo, zhi = 0.85 * kstar, 1.25 * kstar
    m = (k >= zlo) & (k <= zhi)
    axins = ax.inset_axes([0.13, 0.56, 0.38, 0.40])
    for row in Kmat:
        axins.plot(k, row, color="tab:blue", lw=0.8, alpha=0.6)
    axins.plot(k, k, "--", color="0.6", lw=1.2)
    axins.set_xlim(zlo, zhi)
    yv = np.concatenate([Kmat.min(axis=0)[m], Kmat.max(axis=0)[m], k[m]])
    axins.set_ylim(float(yv.min()), float(yv.max()))
    axins.tick_params(labelsize=labelsize)
    ax.indicate_inset_zoom(axins, edgecolor="0.5")


plt.rcParams.update({"font.family": "serif", "figure.dpi": 80, "font.size": 16,
                     "axes.labelsize": 17, "axes.titlesize": 16,
                     "xtick.labelsize": 15, "ytick.labelsize": 15})
os.makedirs(figures_dir, exist_ok=True)

# zeta = 0: policy and Euler residuals side by side
k, Kmat, Rmat = policy_bundle("z0")
fig, (axL, axR) = plt.subplots(1, 2, figsize=(14, 5.5))
plot_policy(axL, k, Kmat, labels["z0"])
axL.set_title("Policy")
axL.legend(fontsize=13, loc="lower right")
add_inset(axL, k, Kmat, 10)
plot_resid(axR, k, Rmat, labels["z0"])
axR.set_title(r"Generalized Euler residuals at $\zeta=0$")
fig.tight_layout()
out = os.path.join(figures_dir, "stochastic_d_01_band_br.pdf")
fig.savefig(out)
plt.close(fig)
print("wrote", os.path.relpath(out))

# zeta = +/- 1.5 sigma_zeta: columns are the two shock slices, rows policy / resid
fig, axes = plt.subplots(2, 2, figsize=(14, 10), squeeze=False)
for col, name in enumerate(("zm", "zp")):
    k, Kmat, Rmat = policy_bundle(name)
    zlab = labels[name]
    plot_policy(axes[0][col], k, Kmat, zlab)
    axes[0][col].set_title(rf"Policy, {names[name]} shock: $\zeta = {zlab}$")
    axes[0][col].legend(fontsize=12, loc="lower right")
    add_inset(axes[0][col], k, Kmat, 9)
    plot_resid(axes[1][col], k, Rmat, zlab)
    axes[1][col].set_title(rf"Generalized Euler residuals, $\zeta = {zlab}$")
fig.tight_layout()
out2 = os.path.join(figures_dir, "stochastic_d_01_zeta_pm_br.pdf")
fig.savefig(out2)
plt.close(fig)
print("wrote", os.path.relpath(out2))
