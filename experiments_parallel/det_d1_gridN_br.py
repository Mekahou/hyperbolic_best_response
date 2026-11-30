"""Deterministic, d = 1, best-response gradient, training-grid refinement, parallel.

Run:  python experiments_parallel/det_d1_gridN_br.py [num_seeds] [num_workers]

Training grid sizes 15, 150, 300 on the same interval, test grid fixed at 500 points.
Where the classical methods get worse as the grid is refined, this shows the
best-response gradient recovers the closed-form solution at every N.
Per N, two files in results/hyperbolic_deterministic/:
  deterministic_summary_d_1_gridN_<N>_br.csv    one row per seed, statistics
  deterministic_policies_d_1_gridN_<N>_br.csv   one row per test point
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

grid_sizes = [15, 150, 300]

alpha = econ_params["alpha"]
delta = econ_params["delta"]
beta = econ_params["beta_medium"]
d = econ_params["d_1"]
width = train_params["width"]

# test grid, 500 points on the fixed interval, so errors are comparable across N
k_test = capital_grid(alpha, delta, d, grid_params["low_coeff"], grid_params["up_coeff"], 500)
a, b = float(k_test[0]), float(k_test[-1])
K_true = closed_form(k_test, alpha, delta, beta)

here = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(here, "..", "results", "hyperbolic_deterministic")

fields = ["gradient", "seed", "seed_used", "retries", "status", "epochs", "train_loss", "train_resid_max",
          "k_rel_err_max", "k_rel_err_min", "k_rel_err_median",
          "resid_max", "resid_min", "resid_median",
          "d", "beta", "width", "num_k", "seconds"]


def summary_path(num_k):
    return os.path.join(out_dir, f"deterministic_summary_d_1_gridN_{num_k}_br.csv")


def policies_path(num_k):
    return os.path.join(out_dir, f"deterministic_policies_d_1_gridN_{num_k}_br.csv")


def run_one(job):
    num_k, seed = job
    torch.set_num_threads(1)

    # training grid of num_k points on the same interval as the test grid
    k_train = capital_grid(alpha, delta, d, grid_params["low_coeff"], grid_params["up_coeff"], num_k)

    def make_net():
        return PolicyNet(a, b, width, train_params["n_hidden"])

    def residual_fn(net):
        return euler_residual(net, k_train, alpha, delta, beta, d, best_response=True)

    t0 = time.time()
    net, status, epochs, loss, seed_used, retries = train_with_retries(make_net, residual_fn, seed, train_params)
    seconds = time.time() - t0

    # residuals on the training and test grids, exact value so best_response does not matter
    r_train = euler_residual(net, k_train, alpha, delta, beta, d).detach().abs()
    r_test = euler_residual(net, k_test, alpha, delta, beta, d).detach().abs()
    with torch.no_grad():
        K_hat = net(k_test)
    rel_err = ((K_hat - K_true).abs() / K_true)

    row = dict(gradient="br", seed=seed, seed_used=seed_used, retries=retries,
               status=status, epochs=epochs,
               train_loss=loss, train_resid_max=r_train.max().item(),
               k_rel_err_max=rel_err.max().item(), k_rel_err_min=rel_err.min().item(),
               k_rel_err_median=rel_err.median().item(),
               resid_max=r_test.max().item(), resid_min=r_test.min().item(),
               resid_median=r_test.median().item(),
               d=d, beta=beta, width=width, num_k=num_k, seconds=seconds)
    curves = {f"K_{seed}": K_hat.tolist(),
              f"rel_err_{seed}": rel_err.tolist(),
              f"resid_{seed}": r_test.tolist()}
    return num_k, row, curves


def load_policies(num_k):
    if not os.path.exists(policies_path(num_k)):
        return {"k": k_test.tolist(), "K_true": K_true.tolist()}
    with open(policies_path(num_k)) as fh:
        rows = list(csv.DictReader(fh))
    return {name: [float(r[name]) for r in rows] for name in rows[0]}


def save_policies(num_k, cols):
    with open(policies_path(num_k), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(cols.keys())
        writer.writerows(zip(*cols.values()))


def done_jobs():
    done = set()
    for num_k in grid_sizes:
        if os.path.exists(summary_path(num_k)):
            with open(summary_path(num_k)) as fh:
                done |= {(num_k, int(r["seed"])) for r in csv.DictReader(fh)}
    return done


if __name__ == "__main__":
    num_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    num_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8

    os.makedirs(out_dir, exist_ok=True)
    jobs = [(n, s) for n in grid_sizes for s in range(num_seeds)]
    jobs = [j for j in jobs if j not in done_jobs()]
    print(f"{len(jobs)} jobs to run, {num_workers} workers")

    handles, writers, cols = {}, {}, {}
    for num_k in grid_sizes:
        new_file = not os.path.exists(summary_path(num_k))
        handles[num_k] = open(summary_path(num_k), "a", newline="")
        writers[num_k] = csv.DictWriter(handles[num_k], fieldnames=fields)
        if new_file:
            writers[num_k].writeheader()
        cols[num_k] = load_policies(num_k)

    with mp.get_context("spawn").Pool(num_workers) as pool:
        for num_k, row, curves in pool.imap_unordered(run_one, jobs):
            writers[num_k].writerow(row)
            handles[num_k].flush()
            cols[num_k].update(curves)
            save_policies(num_k, cols[num_k])
            print(f"N {num_k:3d} seed {row['seed']:2d}  {row['status']:10s}  epochs {row['epochs']:6d}  "
                  f"loss {row['train_loss']:.2e}  rel err max {row['k_rel_err_max']:.2e}  {row['seconds']:5.1f}s")

    for h in handles.values():
        h.close()
