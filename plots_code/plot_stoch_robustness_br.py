"""stochastic robustness over the present bias, best-response gradient.

One 1x2 figure combining the three shock slices for one (d, beta) cell.
Run:  python plots_code/plot_stoch_robustness_br.py <d> <beta>    e.g. 1 0.75 or 0.1 0.25

Reads results/hyperbolic_stochastic/stochastic_policies_d_<d>_beta<beta>_{z0,zm,zp}_br.csv.
Writes figures/stochastic_d_<d>_beta<beta>_br.pdf.
"""

import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

here = os.path.dirname(os.path.abspath(__file__))
results_dir = os.path.join(here, "..", "results", "hyperbolic_stochastic")
figures_dir = os.path.join(here, "..", "figures")

d = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
beta = float(sys.argv[2]) if len(sys.argv) > 2 else 0.75
is_d1 = abs(d - 1.0) < 1e-12
is_b025 = abs(beta - 0.25) < 1e-12
dtag = "1" if is_d1 else "01"
btag = f"{beta:g}".replace("0.", "0")   # 0.75 -> 075, 0.25 -> 025

# shock slices in ascending zeta, as the legend reads
order = ["zm", "z0", "zp"]
colors = {"zm": "tab:blue", "z0": "black", "zp": "tab:orange"}
labels = {"zm": r"-1.5\sigma_\zeta", "z0": "0", "zp": r"+1.5\sigma_\zeta"}


def read_columns(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return {name: np.array([float(r[name]) for r in rows]) for name in rows[0]}


def policy_bundle(name):
    # k, policy matrix, relative-error matrix (d = 1 only), residual matrix for one slice
    pol = read_columns(os.path.join(results_dir, f"stochastic_policies_d_{dtag}_beta{btag}_{name}_br.csv"))
    k = pol["k"]
    seeds = sorted(int(c[2:]) for c in pol if c.startswith("K_") and c != "K_true")
    Kmat = np.array([pol[f"K_{s}"] for s in seeds])
    Rmat = np.array([pol[f"resid_{s}"] for s in seeds])
    Emat = np.abs(Kmat - pol["K_true"]) / pol["K_true"] if is_d1 else None
    return k, Kmat, Emat, Rmat


def median_crossing(k, K_med):
    # first k where the median policy crosses the 45-degree line from above
    g = K_med - k
    for i in range(len(g) - 1):
        if g[i] > 0 and g[i + 1] <= 0:
            return float(k[i] + g[i] / (g[i] - g[i + 1]) * (k[i + 1] - k[i]))
    return None


plt.rcParams.update({"font.family": "serif", "figure.dpi": 80, "font.size": 16,
                     "axes.labelsize": 17, "axes.titlesize": 16,
                     "xtick.labelsize": 15, "ytick.labelsize": 15})
os.makedirs(figures_dir, exist_ok=True)

fig, (axL, axR) = plt.subplots(1, 2, figsize=(14, 5.5))
curves_L, seeds_by = [], {}
kstar = None
for name in order:
    k, Kmat, Emat, Rmat = policy_bundle(name)
    color, zlab = colors[name], labels[name]
    for i, row in enumerate(Kmat):
        axL.plot(k, row, color=color, lw=0.8, alpha=0.5,
                 label=rf"$\zeta = {zlab}$" if i == 0 else None)
    # right panel: relative errors against the closed form at d = 1, Euler residuals otherwise
    for i, row in enumerate(Emat if is_d1 else Rmat):
        axR.plot(k, np.maximum(row, 1e-16), color=color, lw=0.8, alpha=0.5,
                 label=rf"$\zeta = {zlab}$" if i == 0 else None)
    curves_L += [Kmat.min(axis=0), Kmat.max(axis=0)]
    seeds_by[name] = (k, Kmat)
    if name == "z0":
        kstar = median_crossing(k, np.median(Kmat, axis=0))

axL.plot(k, k, "--", color="0.6", lw=1.2, label="45-degree")
axL.set_xlabel("$k$")
axL.set_ylabel(r"$\hat{K}(k,\zeta;\theta)$")
axL.set_title("Policy")
axL.legend(fontsize=13, loc="upper left")
axR.set_yscale("log")
axR.set_xlabel("$k$")
if is_d1:
    axR.set_ylabel("relative errors")
    axR.set_title("Relative errors")
else:
    axR.set_ylabel(r"$|r(k,\zeta;\theta)|$")
    axR.set_title("Generalized Euler residuals")
axR.legend(fontsize=13)

# window: d != 1 always shows the full training range, d = 1 only at beta = 0.25
if (not is_d1) or is_b025:
    axL.set_xlim(k.min(), k.max())
    axR.set_xlim(k.min(), k.max())
if is_b025:
    # fit the policy y-axis to the policies, not the 45-degree line
    yv = np.concatenate(curves_L)
    ylo, yhi = float(yv.min()), float(yv.max())
    pad = 0.05 * (yhi - ylo)
    axL.set_ylim(ylo - pad, yhi + pad)

# zoom inset at the 45-degree crossing, all seeds x all shocks
# d = 1: beta = 0.25 only, window 0.85 to 1.25 k*
# d != 1: both cells, zoom 2x at beta = 0.75 and 1.5x at beta = 0.25 relative to that window
if kstar is not None and (is_b025 or not is_d1):
    if is_d1:
        zlo, zhi = 0.85 * kstar, 1.25 * kstar
    else:
        zfac = 2.0 if abs(beta - 0.75) < 1e-9 else (1.5 if is_b025 else 1.0)
        hw = 0.20 / zfac
        zlo, zhi = (1.05 - hw) * kstar, (1.05 + hw) * kstar
    axins = axL.inset_axes([0.55, 0.10, 0.40, 0.42])
    for name, (kk, Kseed) in seeds_by.items():
        for row in Kseed:
            axins.plot(kk, row, color=colors[name], lw=0.7, alpha=0.5)
    axins.plot(k, k, "--", color="0.6", lw=1.2)
    axins.set_xlim(zlo, zhi)
    allv = np.concatenate([Kseed[:, (kk >= zlo) & (kk <= zhi)].ravel() for kk, Kseed in seeds_by.values()]
                          + [k[(k >= zlo) & (k <= zhi)]])
    axins.set_ylim(float(allv.min()), float(allv.max()))
    axins.tick_params(labelsize=9)
    axins.xaxis.set_major_locator(MaxNLocator(4))
    axins.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axL.indicate_inset_zoom(axins, edgecolor="0.5")

fig.tight_layout()
out = os.path.join(figures_dir, f"stochastic_d_{dtag}_beta{btag}_br.pdf")
fig.savefig(out)
plt.close(fig)
print(f"d = {d:g}, beta = {beta:g}: wrote", os.path.relpath(out))
