"""Deterministic, d = 1, beta = 0.75, best-response vs full gradient, width sweep, table.

Reads results/hyperbolic_deterministic/deterministic_summary_d_1_beta075_width_full_vs_br.csv.
Writes figures/deterministic_d_1_beta075_width_full_vs_br.tex.
"""

import csv
import os

here = os.path.dirname(os.path.abspath(__file__))
results_dir = os.path.join(here, "..", "results", "hyperbolic_deterministic")
figures_dir = os.path.join(here, "..", "figures")

success_tol = 0.05
widths = [32, 64, 128, 256]


def n_params(width):
    return width ** 2 + 4 * width + 1


with open(os.path.join(results_dir, "deterministic_summary_d_1_beta075_width_full_vs_br.csv")) as fh:
    rows = list(csv.DictReader(fh))


def rate(width, gradient):
    r = [x for x in rows if int(x["width"]) == width and x["gradient"] == gradient]
    succeeded = sum(float(x["k_rel_err_max"]) < success_tol for x in r)
    return f"${succeeded}/{len(r)}$"


def group(n):
    # thousands separator as LaTeX-safe {,}
    return f"{n:,}".replace(",", "{,}")


ncol = len(widths)
col_spec = "l" + "c" * ncol
header = " & ".join(f"${w}$" for w in widths)
params = " & ".join(f"${group(n_params(w))}$" for w in widths)
br = " & ".join(rate(w, "br") for w in widths)

tex = rf"""\begin{{table}}[H]
	\centering
	\begin{{tabular}}{{{col_spec}}}
		\toprule
		Hidden width & {header} \\
		Number of parameters & {params} \\
		\midrule
		Best-response gradient & {br} \\
		\bottomrule
	\end{{tabular}}
	\caption{{Success rate of the best-response gradient at $d = 1$ and $\beta = 0.75$, by hidden width. A seed succeeds if the maximum relative error of its policy against the closed form on the test grid is below $5$ percent.}}
	\label{{tab:reliability}}
\end{{table}}
"""

os.makedirs(figures_dir, exist_ok=True)
out = os.path.join(figures_dir, "deterministic_d_1_beta075_width_full_vs_br.tex")
with open(out, "w") as fh:
    fh.write(tex)
print("wrote", os.path.relpath(out))
print(tex)
