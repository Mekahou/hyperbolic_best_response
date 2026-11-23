"""Deterministic, d = 1, best-response vs full gradient, activation sweep, parallel.

Activations tanh, sigmoid, silu, width 128. One file in
results/hyperbolic_deterministic/:
  deterministic_summary_d_1_activations_full_vs_br.csv    one row per job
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

activations = {"tanh": torch.nn.Tanh, "sigmoid": torch.nn.Sigmoid,
               "silu": torch.nn.SiLU}

alpha = econ_params["alpha"]
delta = econ_params["delta"]
beta = econ_params["beta_medium"]
d = econ_params["d_1"]
width = train_params["width"]

k_train = capital_grid(alpha, delta, d, grid_params["low_coeff"], grid_params["up_coeff"], grid_params["num_k_det"])
k_test = capital_grid(alpha, delta, d, grid_params["low_coeff"], grid_params["up_coeff"], 500)
a, b = float(k_train[0]), float(k_train[-1])
K_true = closed_form(k_test, alpha, delta, beta)

here = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(here, "..", "results", "hyperbolic_deterministic")
summary_path = os.path.join(out_dir, "deterministic_summary_d_1_activations_full_vs_br.csv")

fields = ["activation", "gradient", "seed", "seed_used", "retries", "status", "epochs",
          "train_loss", "train_resid_max",
          "k_rel_err_max", "k_rel_err_min", "k_rel_err_median",
          "resid_max", "resid_min", "resid_median",
          "d", "beta", "width", "seconds"]


def run_one(job):
    activation, gradient, seed = job
    best_response = gradient == "br"
    torch.set_num_threads(1)

    def make_net():
        return PolicyNet(a, b, width, train_params["n_hidden"], activation=activations[activation])

    def residual_fn(net):
        return euler_residual(net, k_train, alpha, delta, beta, d, best_response)

    t0 = time.time()
    net, status, epochs, loss, seed_used, retries = train_with_retries(make_net, residual_fn, seed, train_params)
    seconds = time.time() - t0

    r_train = euler_residual(net, k_train, alpha, delta, beta, d).detach().abs()
    r_test = euler_residual(net, k_test, alpha, delta, beta, d).detach().abs()
    with torch.no_grad():
        K_hat = net(k_test)
    rel_err = ((K_hat - K_true).abs() / K_true)

    return dict(activation=activation, gradient=gradient, seed=seed,
                seed_used=seed_used, retries=retries, status=status, epochs=epochs,
                train_loss=loss, train_resid_max=r_train.max().item(),
                k_rel_err_max=rel_err.max().item(), k_rel_err_min=rel_err.min().item(),
                k_rel_err_median=rel_err.median().item(),
                resid_max=r_test.max().item(), resid_min=r_test.min().item(),
                resid_median=r_test.median().item(),
                d=d, beta=beta, width=width, seconds=seconds)


def done_jobs():
    if not os.path.exists(summary_path):
        return set()
    with open(summary_path) as fh:
        return {(r["activation"], r["gradient"], int(r["seed"])) for r in csv.DictReader(fh)}


if __name__ == "__main__":
    num_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    num_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8

    os.makedirs(out_dir, exist_ok=True)
    jobs = [(act, g, s) for act in activations for g in ("br", "full") for s in range(num_seeds)]
    jobs = [j for j in jobs if j not in done_jobs()]
    print(f"{len(jobs)} jobs to run, {num_workers} workers")

    new_file = not os.path.exists(summary_path)
    with open(summary_path, "a", newline="") as fh, mp.get_context("spawn").Pool(num_workers) as pool:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if new_file:
            writer.writeheader()
        for row in pool.imap_unordered(run_one, jobs):
            writer.writerow(row)
            fh.flush()
            print(f"{row['activation']:8s} {row['gradient']:4s} seed {row['seed']:2d}  {row['status']:10s}  "
                  f"loss {row['train_loss']:.2e}  rel err max {row['k_rel_err_max']:.2e}  {row['seconds']:5.1f}s")
