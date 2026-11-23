"""Deterministic, d = 0.1, best-response gradient, parallel.

Run:  python experiments_parallel/det_d_01_br.py [num_seeds] [num_workers]

No closed form at d = 0.1, so relative errors are nan. Two files in
results/hyperbolic_deterministic/:
  deterministic_summary_d_01_br.csv    one row per seed, statistics
  deterministic_policies_d_01_br.csv   one row per test point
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
from hyperbolic_br.hyperbolic_deterministic import capital_grid, euler_residual

alpha = econ_params["alpha"]
delta = econ_params["delta"]
beta = econ_params["beta_medium"]
d = econ_params["d_not_1"]
width = train_params["width"]

k_train = capital_grid(alpha, delta, d, grid_params["low_coeff"], grid_params["up_coeff"], grid_params["num_k_det"])
k_test = capital_grid(alpha, delta, d, grid_params["low_coeff"], grid_params["up_coeff"], 500)
a, b = float(k_train[0]), float(k_train[-1])
nan = float("nan")

here = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(here, "..", "results", "hyperbolic_deterministic")
summary_path = os.path.join(out_dir, "deterministic_summary_d_01_br.csv")
policies_path = os.path.join(out_dir, "deterministic_policies_d_01_br.csv")

fields = ["gradient", "seed", "seed_used", "retries", "status", "epochs", "train_loss", "train_resid_max",
          "k_rel_err_max", "k_rel_err_min", "k_rel_err_median",
          "resid_max", "resid_min", "resid_median",
          "d", "beta", "width", "seconds"]


def run_one(job):
    gradient, seed = job
    torch.set_num_threads(1)

    def make_net():
        return PolicyNet(a, b, width, train_params["n_hidden"])

    def residual_fn(net):
        return euler_residual(net, k_train, alpha, delta, beta, d, best_response=True)

    t0 = time.time()
    net, status, epochs, loss, seed_used, retries = train_with_retries(make_net, residual_fn, seed, train_params)
    seconds = time.time() - t0

    r_train = euler_residual(net, k_train, alpha, delta, beta, d).detach().abs()
    r_test = euler_residual(net, k_test, alpha, delta, beta, d).detach().abs()
    with torch.no_grad():
        K_hat = net(k_test)

    row = dict(gradient=gradient, seed=seed, seed_used=seed_used, retries=retries,
               status=status, epochs=epochs,
               train_loss=loss, train_resid_max=r_train.max().item(),
               k_rel_err_max=nan, k_rel_err_min=nan, k_rel_err_median=nan,
               resid_max=r_test.max().item(), resid_min=r_test.min().item(),
               resid_median=r_test.median().item(),
               d=d, beta=beta, width=width, seconds=seconds)
    curves = {f"K_{seed}": K_hat.tolist(),
              f"resid_{seed}": r_test.tolist()}
    return row, curves


def load_policies():
    if not os.path.exists(policies_path):
        return {"k": k_test.tolist(), "K_true": [nan] * len(k_test)}
    with open(policies_path) as fh:
        rows = list(csv.DictReader(fh))
    return {name: [float(r[name]) for r in rows] for name in rows[0]}


def save_policies(cols):
    with open(policies_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(cols.keys())
        writer.writerows(zip(*cols.values()))


def done_jobs():
    if not os.path.exists(summary_path):
        return set()
    with open(summary_path) as fh:
        return {(row["gradient"], int(row["seed"])) for row in csv.DictReader(fh)}


if __name__ == "__main__":
    num_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    num_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8

    os.makedirs(out_dir, exist_ok=True)
    jobs = [("br", s) for s in range(num_seeds)]
    jobs = [j for j in jobs if j not in done_jobs()]
    print(f"{len(jobs)} jobs to run, {num_workers} workers, writing {summary_path}")

    new_file = not os.path.exists(summary_path)
    cols = load_policies()
    with open(summary_path, "a", newline="") as fh, mp.get_context("spawn").Pool(num_workers) as pool:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if new_file:
            writer.writeheader()
        for row, curves in pool.imap_unordered(run_one, jobs):
            writer.writerow(row)
            fh.flush()
            cols.update(curves)
            save_policies(cols)
            print(f"{row['gradient']:4s} seed {row['seed']:2d}  {row['status']:10s}  epochs {row['epochs']:6d}  "
                  f"loss {row['train_loss']:.2e}  resid max {row['resid_max']:.2e}  {row['seconds']:5.1f}s")
