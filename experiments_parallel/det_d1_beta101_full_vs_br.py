"""Deterministic, d = 1, beta = 1.1 (future bias), best-response vs full gradient, parallel.

Run:  python experiments_parallel/det_d1_beta101_full_vs_br.py [num_seeds] [num_workers]

Exactly like det_d1_full_vs_br.py with two changes: beta = 1.1, and the upper bound
coefficient is twice that of det_d1_full_vs_br.py (so the grid top covers the beta = 1.1
fixed point, which sits above k_bar). Three files in results/hyperbolic_deterministic/:
  deterministic_summary_d_1_beta101_full_vs_br.csv    one row per job, statistics
  deterministic_policies_d_1_beta101_br.csv           one row per test point
  deterministic_policies_d_1_beta101_full.csv         one row per test point
Both are updated as jobs finish, and jobs already in the summary are skipped on restart.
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

# resolve the calibration menu for this experiment
alpha = econ_params["alpha"]
delta = econ_params["delta"]
beta = 1.1  # future bias, the first of the two changes from det_d1_full_vs_br.py
d = econ_params["d_1"]
width = train_params["width"]
up_coeff = 2 * grid_params["up_coeff"]  # the second change: twice the upper bound coefficient

# training grid, 30 points, and test grid, 500 points on the same interval
k_train = capital_grid(alpha, delta, d, grid_params["low_coeff"], up_coeff, grid_params["num_k_det"])
k_test = capital_grid(alpha, delta, d, grid_params["low_coeff"], up_coeff, 500)
a, b = float(k_train[0]), float(k_train[-1])
K_true = closed_form(k_test, alpha, delta, beta)

here = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(here, "..", "results", "hyperbolic_deterministic")
summary_path = os.path.join(out_dir, "deterministic_summary_d_1_beta101_full_vs_br.csv")
policies_path = {"br": os.path.join(out_dir, "deterministic_policies_d_1_beta101_br.csv"),
                 "full": os.path.join(out_dir, "deterministic_policies_d_1_beta101_full.csv")}

fields = ["gradient", "seed", "seed_used", "retries", "status", "epochs", "train_loss", "train_resid_max",
          "k_rel_err_max", "k_rel_err_min", "k_rel_err_median",
          "resid_max", "resid_min", "resid_median",
          "d", "beta", "width", "seconds"]


def run_one(job):
    # one (gradient, seed) job, returns one summary row and the curves on the test grid
    gradient, seed = job
    best_response = gradient == "br"
    torch.set_num_threads(1)
    def make_net():
        return PolicyNet(a, b, width, train_params["n_hidden"])

    def residual_fn(net):
        return euler_residual(net, k_train, alpha, delta, beta, d, best_response)

    t0 = time.time()
    net, status, epochs, loss, seed_used, retries = train_with_retries(make_net, residual_fn, seed, train_params)
    seconds = time.time() - t0

    # residuals on the training and test grids, exact value so best_response does not matter
    r_train = euler_residual(net, k_train, alpha, delta, beta, d).detach().abs()
    r_test = euler_residual(net, k_test, alpha, delta, beta, d).detach().abs()
    with torch.no_grad():
        K_hat = net(k_test)
    rel_err = ((K_hat - K_true).abs() / K_true)

    row = dict(gradient=gradient, seed=seed, seed_used=seed_used, retries=retries,
               status=status, epochs=epochs,
               train_loss=loss, train_resid_max=r_train.max().item(),
               k_rel_err_max=rel_err.max().item(), k_rel_err_min=rel_err.min().item(),
               k_rel_err_median=rel_err.median().item(),
               resid_max=r_test.max().item(), resid_min=r_test.min().item(),
               resid_median=r_test.median().item(),
               d=d, beta=beta, width=width, seconds=seconds)
    curves = {f"K_{seed}": K_hat.tolist(),
              f"rel_err_{seed}": rel_err.tolist(),
              f"resid_{seed}": r_test.tolist()}
    return row, curves


def load_policies(gradient):
    # existing policies file as {column: list of 500 values}, or the fixed columns if none
    if not os.path.exists(policies_path[gradient]):
        return {"k": k_test.tolist(), "K_true": K_true.tolist()}
    with open(policies_path[gradient]) as fh:
        rows = list(csv.DictReader(fh))
    return {name: [float(r[name]) for r in rows] for name in rows[0]}


def save_policies(gradient, cols):
    # rewrite the policies file, one row per test point
    with open(policies_path[gradient], "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(cols.keys())
        writer.writerows(zip(*cols.values()))


def done_jobs():
    # (gradient, seed) pairs already in the summary file
    if not os.path.exists(summary_path):
        return set()
    with open(summary_path) as fh:
        return {(row["gradient"], int(row["seed"])) for row in csv.DictReader(fh)}


if __name__ == "__main__":
    num_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    num_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8

    os.makedirs(out_dir, exist_ok=True)
    jobs = [(g, s) for g in ("br", "full") for s in range(num_seeds)]
    jobs = [j for j in jobs if j not in done_jobs()]
    print(f"{len(jobs)} jobs to run, {num_workers} workers, writing {summary_path}")

    new_file = not os.path.exists(summary_path)
    cols = {g: load_policies(g) for g in ("br", "full")}
    with open(summary_path, "a", newline="") as fh, mp.get_context("spawn").Pool(num_workers) as pool:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if new_file:
            writer.writeheader()
        for row, curves in pool.imap_unordered(run_one, jobs):
            writer.writerow(row)
            fh.flush()
            cols[row["gradient"]].update(curves)
            save_policies(row["gradient"], cols[row["gradient"]])
            print(f"{row['gradient']:4s} seed {row['seed']:2d}  {row['status']:10s}  epochs {row['epochs']:6d}  "
                  f"loss {row['train_loss']:.2e}  rel err max {row['k_rel_err_max']:.2e}  {row['seconds']:5.1f}s")
