"""stochastic, d = 1, beta = 0.25, best-response gradient, parallel.

Run:  python experiments_parallel/stoch_d1_beta025_br.py [num_seeds] [num_workers]

Robustness over the present bias. Closed form benchmark at d = 1. At beta = 0.25 the
fixed point sits near the bottom of the window, so capital is log spaced on
[0.1 k_bar, k_bar] for both the training and the test grid. Evaluated at three shock
slices, zeta in {0, -1.5 sigma_zeta, +1.5 sigma_zeta}. Files in
results/hyperbolic_stochastic/:
  stochastic_summary_d_1_beta025_br.csv        one row per seed, statistics
  stochastic_policies_d_1_beta025_z0_br.csv    one row per test point, zeta = 0
  stochastic_policies_d_1_beta025_zm_br.csv    one row per test point, zeta = -1.5 sigma
  stochastic_policies_d_1_beta025_zp_br.csv    one row per test point, zeta = +1.5 sigma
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
from hyperbolic_br.hyperbolic_stochastic import shock_grid, sigma_zeta, gauss_hermite, closed_form, euler_residual

alpha = econ_params["alpha"]
delta = econ_params["delta"]
beta = econ_params["beta_low"]
d = econ_params["d_1"]
rho = econ_params["rho"]
sigma = econ_params["sigma"]
width = train_params["width"]

sz = sigma_zeta(rho, sigma)
xi, w = gauss_hermite(grid_params["num_gh"])

# training grid, num_k_stoch x num_zeta, capital log spaced on [low_coeff k_bar, up_coeff k_bar]
kb = k_bar(alpha, delta, d)
a, b = grid_params["low_coeff"] * kb, grid_params["up_coeff"] * kb
k_points = torch.logspace(math.log10(a), math.log10(b), grid_params["num_k_stoch"])
k_train, zeta_train = shock_grid(k_points, grid_params["num_zeta"], grid_params["n_std_zeta"], rho, sigma)

# test grid, 100 log-spaced capital points on the same interval, at three shock slices
k_test = torch.logspace(math.log10(a), math.log10(b), 100)
slices = {"z0": 0.0, "zm": -1.5 * sz, "zp": 1.5 * sz}

here = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(here, "..", "results", "hyperbolic_stochastic")
summary_path = os.path.join(out_dir, "stochastic_summary_d_1_beta025_br.csv")
policies_path = {name: os.path.join(out_dir, f"stochastic_policies_d_1_beta025_{name}_br.csv") for name in slices}

fields = ["gradient", "seed", "seed_used", "retries", "status", "epochs", "train_loss", "train_resid_max",
          "k_rel_err_max", "k_rel_err_min", "k_rel_err_median",
          "resid_max", "resid_min", "resid_median",
          "d", "beta", "width", "seconds"]


def run_one(job):
    gradient, seed = job
    torch.set_num_threads(1)

    def make_net():
        return PolicyNetStochastic(a, b, sz, width, train_params["n_hidden"])

    def residual_fn(net):
        return euler_residual(net, k_train, zeta_train, alpha, delta, beta, d, rho, sigma, xi, w, best_response=True)

    t0 = time.time()
    net, status, epochs, loss, seed_used, retries = train_with_retries(make_net, residual_fn, seed, train_params)
    seconds = time.time() - t0

    r_train = residual_fn(net).detach().abs()

    # policy, relative error, and residual at each shock slice
    rel_all, resid_all, curves = [], [], {}
    for name, zval in slices.items():
        z = torch.full_like(k_test, zval)
        with torch.no_grad():
            K_hat = net(k_test, z)
        K_true = closed_form(k_test, z, alpha, delta, beta)
        rel = (K_hat - K_true).abs() / K_true
        resid = euler_residual(net, k_test, z, alpha, delta, beta, d, rho, sigma, xi, w).detach().abs()
        rel_all.append(rel)
        resid_all.append(resid)
        curves[name] = {f"K_{seed}": K_hat.tolist(), f"resid_{seed}": resid.tolist()}
    rel_all = torch.cat(rel_all)
    resid_all = torch.cat(resid_all)

    row = dict(gradient=gradient, seed=seed, seed_used=seed_used, retries=retries,
               status=status, epochs=epochs,
               train_loss=loss, train_resid_max=r_train.max().item(),
               k_rel_err_max=rel_all.max().item(), k_rel_err_min=rel_all.min().item(),
               k_rel_err_median=rel_all.median().item(),
               resid_max=resid_all.max().item(), resid_min=resid_all.min().item(),
               resid_median=resid_all.median().item(),
               d=d, beta=beta, width=width, seconds=seconds)
    return row, curves


def k_true_slice(name):
    z = torch.full_like(k_test, slices[name])
    return closed_form(k_test, z, alpha, delta, beta).tolist()


def load_policies(name):
    if not os.path.exists(policies_path[name]):
        return {"k": k_test.tolist(), "K_true": k_true_slice(name)}
    with open(policies_path[name]) as fh:
        rows = list(csv.DictReader(fh))
    return {c: [float(r[c]) for r in rows] for c in rows[0]}


def save_policies(name, cols):
    with open(policies_path[name], "w", newline="") as fh:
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
    cols = {name: load_policies(name) for name in slices}
    with open(summary_path, "a", newline="") as fh, mp.get_context("spawn").Pool(num_workers) as pool:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if new_file:
            writer.writeheader()
        for row, curves in pool.imap_unordered(run_one, jobs):
            writer.writerow(row)
            fh.flush()
            for name in slices:
                cols[name].update(curves[name])
                save_policies(name, cols[name])
            print(f"{row['gradient']:4s} seed {row['seed']:2d}  {row['status']:10s}  epochs {row['epochs']:6d}  "
                  f"loss {row['train_loss']:.2e}  rel err max {row['k_rel_err_max']:.2e}  {row['seconds']:5.1f}s")
