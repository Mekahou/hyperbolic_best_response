# hyperbolic-best-response

Best-response gradients for Markov perfect equilibria with quasi-geometric (hyperbolic) discounting. 

This repository reproduces the figures and tables in the paper *Don't Differentiate Your Future Self: Best-Response Gradients for Markov Perfect Equilibria*. The idea is to solve for a stationary policy by taking gradients through the Euler residual while treating the agent's own future policy as a fixed best response, rather than differentiating through it.

## What is here

- `src/hyperbolic_br/` the importable package (the float64 core)
  - `config.py` calibration menu, dtype and seed setup
  - `network.py` the policy network
  - `training.py` the shared best-response and full-gradient solve loop
  - `hyperbolic_deterministic.py` deterministic model
  - `hyperbolic_stochastic.py` stochastic growth model
  - `fish_war.py` dynamic fish-war game
  - `classical.py` polynomial and spline benchmarks
- `experiments/` scripts that solve a model and write result CSVs to `results/`
- `plots_code/` scripts that read those CSVs and write figures to `figures/`
- `figures/` the generated figures and tables

Each experiment file maps to a specific figure or table. See `plots_code/TODO.md` for the full figure-to-script map.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

Full notes are in `SETUP.md`.

## Running an experiment

Experiments solve the model and write CSV summaries and policies under `results/`. Plot scripts read those CSVs and never re-solve.

```bash
# solve: deterministic model, d = 1, best-response vs full gradient
python experiments/det_d1_full_vs_br.py

# plot: reads results/, writes figures/deterministic_d_1_full_vs_br.pdf
python plots_code/plot_det_d1_full_vs_br.py
```

The `experiments_parallel/` directory holds parallelized copies of the same experiments for multi-core runs.

## Reproducibility

Everything runs in float64 on CPU. Seeds are set through `config.set_seed`, and the `*_full_vs_br` experiments sweep a fixed seed range so the reported success rates can be regenerated.

## Citation

If you use this code, please cite the paper. (BibTeX to be added.)
