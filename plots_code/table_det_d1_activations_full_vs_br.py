"""Deterministic, d = 1, best-response vs full gradient, activation sweep, table.

Reads results/hyperbolic_deterministic/deterministic_summary_d_1_activations_full_vs_br.csv.
Writes figures/deterministic_d_1_activations_full_vs_br.tex.
"""

import csv
import os

here = os.path.dirname(os.path.abspath(__file__))
results_dir = os.path.join(here, "..", "results", "hyperbolic_deterministic")
figures_dir = os.path.join(here, "..", "figures")

success_tol = 0.05
activations = ["tanh", "sigmoid", "silu"]
display = {"tanh": "tanh", "sigmoid": "sigmoid", "silu": "SiLU"}

with open(os.path.join(results_dir, "deterministic_summary_d_1_activations_full_vs_br.csv")) as fh:
    rows = list(csv.DictReader(fh))


def rate(activation, gradient):
    r = [x for x in rows if x["activation"] == activation and x["gradient"] == gradient]
    succeeded = sum(float(x["k_rel_err_max"]) < success_tol for x in r)
    return f"${succeeded}/{len(r)}$"


ncol = len(activations)
col_spec = "l" + "c" * ncol
header = " & ".join(display[a] for a in activations)
br = " & ".join(rate(a, "br") for a in activations)
full = " & ".join(rate(a, "full") for a in activations)

tex = rf"""\begin{{table}}[H]
	\centering
	\begin{{tabular}}{{{col_spec}}}
		\toprule
		Hidden activation & {header} \\
		\midrule
		Best-response gradient & {br} \\
		Full gradient          & {full} \\
		\bottomrule
	\end{{tabular}}
	\caption{{Success rate of the two gradients at $d = 1$ and $\beta = 0.5$, width $128$, by hidden activation. A seed succeeds if the maximum relative error of its policy against the closed form on the test grid is below $5$ percent.}}
	\label{{tab:activation}}
\end{{table}}
"""

os.makedirs(figures_dir, exist_ok=True)
out = os.path.join(figures_dir, "deterministic_d_1_activations_full_vs_br.tex")
with open(out, "w") as fh:
    fh.write(tex)
print("wrote", os.path.relpath(out))
print(tex)
