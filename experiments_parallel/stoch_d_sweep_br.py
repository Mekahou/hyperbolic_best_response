"""stochastic depreciation sweep, d in {0.9, 0.7, 0.5, 0.3}, best-response gradient, parallel.

Run:  python experiments_parallel/stoch_dsweep_br.py [num_seeds] [num_workers]

Continuity in the depreciation rate at zeta = 0, on a fixed log-spaced capital grid
shared by every d: the union [0.1 k_bar(d=1), k_bar(d=0.3)]. No closed form, so
relative errors are nan. Per d, two files in results/hyperbolic_stochastic/:
  stochastic_summary_dsweep_d<d>_br.csv       one row per seed, statistics
  stochastic_policies_dsweep_d<d>_z0_br.csv   one row per test point, zeta = 0
Both are updated as jobs finish, and jobs already in the summary are skipped on restart.
"""

import csv
import math
import os
import sys
import time
import multiprocessing as mp

import torch

from hyperbolic_br.config import econ_params, grid_params, train_params
from hyperbolic_br.network import PolicyNetStochastic
from hyperbolic_br.training import train_with_retries
from hyperbolic_br.hyperbolic_deterministic import k_bar
from hyperbolic_br.hyperbolic_stochastic import shock_grid, sigma_zeta, gauss_hermite, euler_residual

d_values = [0.9, 0.7, 0.5, 0.3]

alpha = econ_params["alpha"]
delta = econ_params["delta"]
beta = econ_params["beta_medium"]
rho = econ_params["rho"]
sigma = econ_params["sigma"]
width = train_params["width"]

sz = sigma_zeta(rho, sigma)
xi, w = gauss_hermite(grid_params["num_gh"])

# fixed grid across all d: union [0.1 k_bar(d=1), k_bar(d=0.3)], log spaced in capital
k_lo = 0.1 * k_bar(alpha, delta, 1.0)
k_hi = k_bar(alpha, delta, 0.3)
k_points = torch.logspace(math.log10(k_lo), math.log10(k_hi), grid_params["num_k_stoch"])
k_train, zeta_train = shock_grid(k_points, grid_params["num_zeta"], grid_params["n_std_zeta"], rho, sigma)
a, b = k_lo, k_hi

# test grid, 100 log-spaced capital points on the same interval, at zeta = 0
k_test = torch.logspace(math.log10(k_lo), math.log10(k_hi), 100)
z_test = torch.zeros_like(k_test)
nan = float("nan")

here = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(here, "..", "results", "hyperbolic_stochastic")

fields = ["gradient", "seed", "seed_used", "retries", "status", "epochs", "train_loss", "train_resid_max",
          "k_rel_err_max", "k_rel_err_min", "k_rel_err_median",
          "resid_max", "resid_min", "resid_median",
          "d", "beta", "width", "seconds"]


def summary_path(d):
    return os.path.join(out_dir, f"stochastic_summary_dsweep_d{d:g}_br.csv")


def policies_path(d):
    return os.path.join(out_dir, f"stochastic_policies_dsweep_d{d:g}_z0_br.csv")


def run_one(job):
    d, seed = job
    torch.set_num_threads(1)

    def make_net():
        return PolicyNetStochastic(a, b, sz, width, train_params["n_hidden"])

    def residual_fn(net):
        return euler_residual(net, k_train, zeta_train, alpha, delta, beta, d, rho, sigma, xi, w, best_response=True)

    t0 = time.time()
    net, status, epochs, loss, seed_used, retries = train_with_retries(make_net, residual_fn, seed, train_params)
    seconds = time.time() - t0

    r_train = residual_fn(net).detach().abs()
    resid = euler_residual(net, k_test, z_test, alpha, delta, beta, d, rho, sigma, xi, w).detach().abs()
    with torch.no_grad():
        K_hat = net(k_test, z_test)

    row = dict(gradient="br", seed=seed, seed_used=seed_used, retries=retries,
               status=status, epochs=epochs,
               train_loss=loss, train_resid_max=r_train.max().item(),
               k_rel_err_max=nan, k_rel_err_min=nan, k_rel_err_median=nan,
               resid_max=resid.max().item(), resid_min=resid.min().item(), resid_median=resid.median().item(),
               d=d, beta=beta, width=width, seconds=seconds)
    curves = {f"K_{seed}": K_hat.tolist(), f"resid_{seed}": resid.tolist()}
    return d, row, curves


def load_policies(d):
    if not os.path.exists(policies_path(d)):
        return {"k": k_test.tolist(), "K_true": [nan] * len(k_test)}
    with open(policies_path(d)) as fh:
        rows = list(csv.DictReader(fh))
    return {name: [float(r[name]) for r in rows] for name in rows[0]}


def save_policies(d, cols):
    with open(policies_path(d), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(cols.keys())
        writer.writerows(zip(*cols.values()))


def done_jobs():
    done = set()
    for d in d_values:
        if os.path.exists(summary_path(d)):
            with open(summary_path(d)) as fh:
                done |= {(d, int(r["seed"])) for r in csv.DictReader(fh)}
    return done


if __name__ == "__main__":
    num_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    num_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8

    os.makedirs(out_dir, exist_ok=True)
    jobs = [(d, s) for d in d_values for s in range(num_seeds)]
    jobs = [j for j in jobs if j not in done_jobs()]
    print(f"{len(jobs)} jobs to run, {num_workers} workers")

    handles, writers, cols = {}, {}, {}
    for d in d_values:
        new_file = not os.path.exists(summary_path(d))
        handles[d] = open(summary_path(d), "a", newline="")
        writers[d] = csv.DictWriter(handles[d], fieldnames=fields)
        if new_file:
            writers[d].writeheader()
        cols[d] = load_policies(d)

    with mp.get_context("spawn").Pool(num_workers) as pool:
        for d, row, curves in pool.imap_unordered(run_one, jobs):
            writers[d].writerow(row)
            handles[d].flush()
            cols[d].update(curves)
            save_policies(d, cols[d])
            print(f"d {d:g} seed {row['seed']:2d}  {row['status']:10s}  epochs {row['epochs']:6d}  "
                  f"loss {row['train_loss']:.2e}  resid max {row['resid_max']:.2e}  {row['seconds']:5.1f}s")

    for h in handles.values():
        h.close()
