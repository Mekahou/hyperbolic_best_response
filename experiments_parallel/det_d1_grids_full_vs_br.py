"""Deterministic, d = 1, best-response vs full gradient, by grid upper bound, parallel.

Run:  python experiments_parallel/det_d1_grids_full_vs_br.py [num_seeds] [num_workers]

Both gradients are run on grids [0.1 k_bar, up k_bar] for up in 0.2, 0.4, 0.6, 0.8, to
show how the success rate depends on the grid. The benchmark grid up = 1.0 is the main
experiment (deterministic_summary_d_1_full_vs_br.csv) and is not repeated here.
One file in results/hyperbolic_deterministic/:
  deterministic_summary_d_1_grids_full_vs_br.csv    one row per (upper bound, gradient, seed)
Rows already in the summary are skipped on restart.
"""

import csv
import os
import sys
import time
import multiprocessing as mp

import torch

from hyperbolic_br.config import econ_params, grid_params, train_params
from hyperbolic_br.network import PolicyNet
from hyperbolic_br.training import train_with_retries
from hyperbolic_br.hyperbolic_deterministic import capital_grid, closed_form, euler_residual

alpha = econ_params["alpha"]
delta = econ_params["delta"]
beta = econ_params["beta_medium"]
d = econ_params["d_1"]
width = train_params["width"]
low = grid_params["low_coeff"]
upper_bounds = [0.2, 0.4, 0.6, 0.8]

here = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(here, "..", "results", "hyperbolic_deterministic")
summary_path = os.path.join(out_dir, "deterministic_summary_d_1_grids_full_vs_br.csv")

fields = ["k_upper", "gradient", "seed", "seed_used", "retries", "status", "epochs", "train_loss",
          "train_resid_max", "k_rel_err_max", "k_rel_err_min", "k_rel_err_median",
          "resid_max", "resid_min", "resid_median", "d", "beta", "width", "seconds"]


def run_one(job):
    # one (upper bound, gradient, seed) job, on the grid [low k_bar, up k_bar]
    up, gradient, seed = job
    best_response = gradient == "br"
    torch.set_num_threads(1)
    k_train = capital_grid(alpha, delta, d, low, up, grid_params["num_k_det"])
    k_test = capital_grid(alpha, delta, d, low, up, 500)
    a, b = float(k_train[0]), float(k_train[-1])
    K_true = closed_form(k_test, alpha, delta, beta)

    def make_net():
        return PolicyNet(a, b, width, train_params["n_hidden"])

    def residual_fn(net):
        return euler_residual(net, k_train, alpha, delta, beta, d, best_response)

    t0 = time.time()
    net, status, epochs, loss, seed_used, retries = train_with_retries(make_net, residual_fn, seed, train_params)
    seconds = time.time() - t0

    r_train = euler_residual(net, k_train, alpha, delta, beta, d).detach().abs()
    r_test = euler_residual(net, k_test, alpha, delta, beta, d).detach().abs()
    with torch.no_grad():
        K_hat = net(k_test)
    rel_err = (K_hat - K_true).abs() / K_true

    row = dict(k_upper=up, gradient=gradient, seed=seed, seed_used=seed_used, retries=retries,
               status=status, epochs=epochs,
               train_loss=loss, train_resid_max=r_train.max().item(),
               k_rel_err_max=rel_err.max().item(), k_rel_err_min=rel_err.min().item(),
               k_rel_err_median=rel_err.median().item(),
               resid_max=r_test.max().item(), resid_min=r_test.min().item(),
               resid_median=r_test.median().item(),
               d=d, beta=beta, width=width, seconds=seconds)
    return row


def done_jobs():
    # (upper bound, gradient, seed) rows already in the summary file
    if not os.path.exists(summary_path):
        return set()
    with open(summary_path) as fh:
        return {(float(row["k_upper"]), row["gradient"], int(row["seed"])) for row in csv.DictReader(fh)}


if __name__ == "__main__":
    num_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    num_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8

    os.makedirs(out_dir, exist_ok=True)
    jobs = [(up, g, s) for up in upper_bounds for g in ("br", "full") for s in range(num_seeds)]
    jobs = [j for j in jobs if j not in done_jobs()]
    print(f"{len(jobs)} jobs to run, {num_workers} workers, writing {summary_path}")

    new_file = not os.path.exists(summary_path)
    with open(summary_path, "a", newline="") as fh, mp.get_context("spawn").Pool(num_workers) as pool:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if new_file:
            writer.writeheader()
        for row in pool.imap_unordered(run_one, jobs):
            writer.writerow(row)
            fh.flush()
            print(f"up {row['k_upper']} {row['gradient']:4s} seed {row['seed']:2d}  {row['status']:10s}  "
                  f"epochs {row['epochs']:6d}  loss {row['train_loss']:.2e}  rel err max {row['k_rel_err_max']:.2e}  {row['seconds']:5.1f}s")
