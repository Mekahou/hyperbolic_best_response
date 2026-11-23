"""Deterministic, d = 0.1, best-response gradient, width sweep, parallel.

Run:  python experiments_parallel/det_d_01_width_br.py [num_seeds] [num_workers]

Hidden layer widths 32, 64, 128. No closed form at d = 0.1, so relative errors are nan.
Per width, two files in results/hyperbolic_deterministic/:
  deterministic_summary_d_01_width_<w>_br.csv    one row per seed, statistics
  deterministic_policies_d_01_width_<w>_br.csv   one row per test point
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

widths = [32, 64, 128]

alpha = econ_params["alpha"]
delta = econ_params["delta"]
beta = econ_params["beta_medium"]
d = econ_params["d_not_1"]

k_train = capital_grid(alpha, delta, d, grid_params["low_coeff"], grid_params["up_coeff"], grid_params["num_k_det"])
k_test = capital_grid(alpha, delta, d, grid_params["low_coeff"], grid_params["up_coeff"], 500)
a, b = float(k_train[0]), float(k_train[-1])
nan = float("nan")

here = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(here, "..", "results", "hyperbolic_deterministic")

fields = ["gradient", "seed", "seed_used", "retries", "status", "epochs", "train_loss", "train_resid_max",
          "k_rel_err_max", "k_rel_err_min", "k_rel_err_median",
          "resid_max", "resid_min", "resid_median",
          "d", "beta", "width", "seconds"]


def summary_path(width):
    return os.path.join(out_dir, f"deterministic_summary_d_01_width_{width}_br.csv")


def policies_path(width):
    return os.path.join(out_dir, f"deterministic_policies_d_01_width_{width}_br.csv")


def run_one(job):
    width, seed = job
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

    row = dict(gradient="br", seed=seed, seed_used=seed_used, retries=retries,
               status=status, epochs=epochs,
               train_loss=loss, train_resid_max=r_train.max().item(),
               k_rel_err_max=nan, k_rel_err_min=nan, k_rel_err_median=nan,
               resid_max=r_test.max().item(), resid_min=r_test.min().item(),
               resid_median=r_test.median().item(),
               d=d, beta=beta, width=width, seconds=seconds)
    curves = {f"K_{seed}": K_hat.tolist(),
              f"resid_{seed}": r_test.tolist()}
    return width, row, curves


def load_policies(width):
    if not os.path.exists(policies_path(width)):
        return {"k": k_test.tolist(), "K_true": [nan] * len(k_test)}
    with open(policies_path(width)) as fh:
        rows = list(csv.DictReader(fh))
    return {name: [float(r[name]) for r in rows] for name in rows[0]}


def save_policies(width, cols):
    with open(policies_path(width), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(cols.keys())
        writer.writerows(zip(*cols.values()))


def done_jobs():
    done = set()
    for width in widths:
        if os.path.exists(summary_path(width)):
            with open(summary_path(width)) as fh:
                done |= {(width, int(r["seed"])) for r in csv.DictReader(fh)}
    return done


if __name__ == "__main__":
    num_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    num_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8

    os.makedirs(out_dir, exist_ok=True)
    jobs = [(w, s) for w in widths for s in range(num_seeds)]
    jobs = [j for j in jobs if j not in done_jobs()]
    print(f"{len(jobs)} jobs to run, {num_workers} workers")

    handles, writers, cols = {}, {}, {}
    for width in widths:
        new_file = not os.path.exists(summary_path(width))
        handles[width] = open(summary_path(width), "a", newline="")
        writers[width] = csv.DictWriter(handles[width], fieldnames=fields)
        if new_file:
            writers[width].writeheader()
        cols[width] = load_policies(width)

    with mp.get_context("spawn").Pool(num_workers) as pool:
        for width, row, curves in pool.imap_unordered(run_one, jobs):
            writers[width].writerow(row)
            handles[width].flush()
            cols[width].update(curves)
            save_policies(width, cols[width])
            print(f"width {width:3d} seed {row['seed']:2d}  {row['status']:10s}  epochs {row['epochs']:6d}  "
                  f"loss {row['train_loss']:.2e}  resid max {row['resid_max']:.2e}  {row['seconds']:5.1f}s")

    for h in handles.values():
        h.close()
