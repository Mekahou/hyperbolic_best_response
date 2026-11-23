"""Fish war, best-response vs full gradient, grid choice sweep, table.

Reads results/fishwar_deterministic/fishwar_summary_grid_choice_full_vs_br.csv and
fishwar_summary_full_vs_br.csv (the x_bar column).
Writes figures/fishwar_grid_choice_full_vs_br.tex.
"""

import csv
import os

here = os.path.dirname(os.path.abspath(__file__))
results_dir = os.path.join(here, "..", "results", "fishwar_deterministic")
figures_dir = os.path.join(here, "..", "figures")

success_tol = 0.05
# grid upper bounds in ascending order, x_bar = 0.547 sits between 0.5 and 0.7
upper_bounds = [0.3, 0.5, "x_bar", 0.7, 0.9]
labels = {0.3: "$0.3$", 0.5: "$0.5$", "x_bar": r"$\bar{x}$", 0.7: "$0.7$", 0.9: "$0.9$"}

with open(os.path.join(results_dir, "fishwar_summary_grid_choice_full_vs_br.csv")) as fh:
    sweep = list(csv.DictReader(fh))
with open(os.path.join(results_dir, "fishwar_summary_full_vs_br.csv")) as fh:
    main = list(csv.DictReader(fh))


def cell_rows(upper, gradient):
    # rows of one (upper bound, gradient) cell, the x_bar column comes from the main experiment
    if upper == "x_bar":
        return [x for x in main if x["gradient"] == gradient]
    return [x for x in sweep if float(x["x_upper"]) == upper and x["gradient"] == gradient]


def rate(upper, gradient):
    r = cell_rows(upper, gradient)
    succeeded = sum(float(x["c_rel_err_max"]) < success_tol for x in r)
    return f"${succeeded}/{len(r)}$"


col_spec = "l" + "c" * len(upper_bounds)
header = " & ".join(labels[u] for u in upper_bounds)
br = " & ".join(rate(u, "br") for u in upper_bounds)
full = " & ".join(rate(u, "full") for u in upper_bounds)

tex = rf"""\begin{{table}}[H]
	\centering
	\begin{{tabular}}{{{col_spec}}}
		\toprule
		Upper bound & {header} \\
		\midrule
		Best-response gradient & {br} \\
		Full gradient & {full} \\
		\bottomrule
	\end{{tabular}}
	\caption{{Success rate of the best-response and full gradients in the fish war, by grid upper bound. The grid lower bound is $0.1\,\bar{{x}}$ throughout, and $\bar{{x}} = 0.547$ is the upper bound used in Figure~\ref{{fig:fishwar}}. A seed succeeds if the maximum relative error of its catch policy against the closed form on the test grid is below $5$ percent.}}
	\label{{tab:fishwar-grid}}
\end{{table}}
"""

os.makedirs(figures_dir, exist_ok=True)
out = os.path.join(figures_dir, "fishwar_grid_choice_full_vs_br.tex")
with open(out, "w") as fh:
    fh.write(tex)
print("wrote", os.path.relpath(out))
print(tex)
