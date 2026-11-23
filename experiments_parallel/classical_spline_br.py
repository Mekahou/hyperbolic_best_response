"""Cubic splines, deterministic d = 0.1, best-response gradient, parallel.

Natural cubic splines at 7, 17, 31, 49 nodes, five seeds each. Everything is as in the
neural-network experiments, only the family changes. No closed form at d = 0.1, so
relative errors are nan, and a solve is reseeded only if it diverges. Per node count,
two files in results/hyperbolic_classical/:
  classical_summary_spline_br.csv               one row per (nodes, seed)
  classical_policies_spline_n<n>_br.csv          one row per test point

Run:  python experiments_parallel/classical_spline_br.py [num_seeds] [num_workers]
"""

import csv
import os
import sys
import time
import multiprocessing as mp

import torch

from hyperbolic_br.config import econ_params, grid_params, train_params
from hyperbolic_br.training import train_with_retries
from hyperbolic_br.hyperbolic_deterministic import capital_grid, f, euler_residual
from hyperbolic_br.classical import SplinePolicy, feasible_init

node_counts = [7, 17, 31, 49]

alpha = econ_params["alpha"]
delta = econ_params["delta"]
beta = econ_params["beta_medium"]
d = econ_params["d_not_1"]

tp = dict(train_params, loss_max=float("inf"))

k_train = capital_grid(alpha, delta, d, grid_params["low_coeff"], grid_params["up_coeff"], grid_params["num_k_det"])
k_test = capital_grid(alpha, delta, d, grid_params["low_coeff"], grid_params["up_coeff"], 500)
a, b = float(k_train[0]), float(k_train[-1])
resources_min = float((f(k_train, alpha) + (1.0 - d) * k_train).min())
nan = float("nan")

here = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(here, "..", "results", "hyperbolic_classical")
summary_path = os.path.join(out_dir, "classical_summary_spline_br.csv")


def policies_path(n):
    return os.path.join(out_dir, f"classical_policies_spline_n{n}_br.csv")


fields = ["nodes", "seed", "seed_used", "retries", "status", "epochs",
          "train_loss", "train_resid_max",
          "k_rel_err_max", "k_rel_err_min", "k_rel_err_median",
          "resid_max", "resid_min", "resid_median",
          "d", "beta", "n_params", "seconds"]


def run_one(job):
    n, seed = job
    torch.set_num_threads(1)

    def make_net():
        net = SplinePolicy(torch.linspace(a, b, n))
        feasible_init(net, resources_min)
        return net

    def residual_fn(net):
        return euler_residual(net, k_train, alpha, delta, beta, d, best_response=True)

    t0 = time.time()
    net, status, epochs, loss, seed_used, retries = train_with_retries(make_net, residual_fn, seed, tp)
    seconds = time.time() - t0

    r_train = euler_residual(net, k_train, alpha, delta, beta, d).detach().abs()
    r_test = euler_residual(net, k_test, alpha, delta, beta, d).detach().abs()
    with torch.no_grad():
        K_hat = net(k_test)

    row = dict(nodes=n, seed=seed, seed_used=seed_used, retries=retries,
               status=status, epochs=epochs,
               train_loss=loss, train_resid_max=r_train.max().item(),
               k_rel_err_max=nan, k_rel_err_min=nan, k_rel_err_median=nan,
               resid_max=r_test.max().item(), resid_min=r_test.min().item(),
               resid_median=r_test.median().item(),
               d=d, beta=beta, n_params=n, seconds=seconds)
    curves = {f"K_{seed}": K_hat.tolist(), f"resid_{seed}": r_test.tolist()}
    return n, row, curves


def load_policies(n):
    if not os.path.exists(policies_path(n)):
        return {"k": k_test.tolist(), "K_true": [nan] * len(k_test)}
    with open(policies_path(n)) as fh:
        rows = list(csv.DictReader(fh))
    return {name: [float(r[name]) for r in rows] for name in rows[0]}


def save_policies(n, cols):
    with open(policies_path(n), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(cols.keys())
        writer.writerows(zip(*cols.values()))


def done_jobs():
    if not os.path.exists(summary_path):
        return set()
    with open(summary_path) as fh:
        return {(int(r["nodes"]), int(r["seed"])) for r in csv.DictReader(fh)}


if __name__ == "__main__":
    num_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    num_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4

    os.makedirs(out_dir, exist_ok=True)
    jobs = [(n, s) for n in node_counts for s in range(num_seeds)]
    jobs = [j for j in jobs if j not in done_jobs()]
    print(f"{len(jobs)} jobs to run, {num_workers} workers, writing {summary_path}")

    new_file = not os.path.exists(summary_path)
    cols = {n: load_policies(n) for n in node_counts}
    with open(summary_path, "a", newline="") as fh, mp.get_context("spawn").Pool(num_workers) as pool:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if new_file:
            writer.writeheader()
        for n, row, curves in pool.imap_unordered(run_one, jobs):
            writer.writerow(row)
            fh.flush()
            cols[n].update(curves)
            save_policies(n, cols[n])
            print(f"spline n={row['nodes']:2d} seed {row['seed']}  {row['status']:10s}  "
                  f"epochs {row['epochs']:6d}  loss {row['train_loss']:.2e}  "
                  f"resid max {row['resid_max']:.2e}  {row['seconds']:5.1f}s")
