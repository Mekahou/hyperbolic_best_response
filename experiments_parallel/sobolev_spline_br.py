"""Sobolev-regularized cubic splines, deterministic d = 0.1, best-response gradient, parallel.

The plain spline oscillates, so we add a curvature penalty mu * theta^T Omega theta to
the loss. The penalty strength mu is chosen separately for each node count on a held-out
validation grid (the midpoints of the training grid, never fit on, distinct from the
500-point test grid). Two phases:
  A search : each (nodes, mu, seed), no reseed, score = median validation residual;
             best mu per node count = the smallest score among the penalties for which
             every seed converged. Writes classical_sobolev_mu_search_br.csv.
  B final  : each (nodes, seed) at the chosen mu, reseed on diverged, policy always saved.
             Writes classical_summary_sobolev_br.csv and classical_policies_sobolev_n<n>_br.csv.

Run:  python experiments_parallel/sobolev_spline_br.py [num_seeds] [num_workers]
"""

import csv
import json
import math
import os
import sys
import time
import multiprocessing as mp

import torch

from hyperbolic_br.config import econ_params, grid_params, train_params, set_seed
from hyperbolic_br.hyperbolic_deterministic import capital_grid, f, euler_residual
from hyperbolic_br.classical import SplinePolicy, sobolev_matrix, feasible_init

node_counts = [7, 17, 31, 49]
mu_grid = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 3.0, 10.0]
search_epochs = train_params["num_epochs"]   # same budget as the final fits, so the mu ranking is not distorted by stopping early

alpha = econ_params["alpha"]
delta = econ_params["delta"]
beta = econ_params["beta_medium"]
d = econ_params["d_not_1"]

k_train = capital_grid(alpha, delta, d, grid_params["low_coeff"], grid_params["up_coeff"], grid_params["num_k_det"])
k_test = capital_grid(alpha, delta, d, grid_params["low_coeff"], grid_params["up_coeff"], 500)
k_val = 0.5 * (k_train[:-1] + k_train[1:])
a, b = float(k_train[0]), float(k_train[-1])
resources_min = float((f(k_train, alpha) + (1.0 - d) * k_train).min())
nodes_of = {n: torch.linspace(a, b, n) for n in node_counts}
omega_of = {n: sobolev_matrix(nodes_of[n]) for n in node_counts}
nan = float("nan")

here = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(here, "..", "results", "hyperbolic_classical")
summary_path = os.path.join(out_dir, "classical_summary_sobolev_br.csv")
search_path = os.path.join(out_dir, "classical_sobolev_mu_search_br.csv")
best_mu_path = os.path.join(out_dir, "classical_sobolev_best_mu_br.json")

fields = ["nodes", "mu", "seed", "seed_used", "retries", "status", "epochs",
          "train_loss", "train_resid_max",
          "k_rel_err_max", "k_rel_err_min", "k_rel_err_median",
          "resid_max", "resid_min", "resid_median",
          "d", "beta", "n_params", "seconds"]


def policies_path(n):
    return os.path.join(out_dir, f"classical_policies_sobolev_n{n}_br.csv")


def solve(net, omega, mu, num_epochs):
    # Adam on the mean squared Euler residual plus the Sobolev penalty mu * theta^T Omega theta
    opt = torch.optim.Adam(net.parameters(), lr=train_params["lr"])
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=train_params["step_size"], gamma=train_params["lr_gamma"])
    status = "max_epochs"
    for epoch in range(num_epochs):
        opt.zero_grad()
        r = euler_residual(net, k_train, alpha, delta, beta, d, best_response=True)
        loss = (r ** 2).mean() + mu * (net.theta @ omega @ net.theta)
        loss_val = loss.item()
        if not math.isfinite(loss_val):
            status = "diverged"
            break
        loss.backward()
        opt.step()
        sched.step()
        if loss_val < train_params["tol"]:
            status = "converged"
            break
    return status, epoch + 1


def make_net(n):
    net = SplinePolicy(nodes_of[n])
    feasible_init(net, resources_min)
    return net


def search_one(job):
    # one (nodes, mu, seed): fit with the penalty, score by validation residual (no reseed)
    n, mu, seed = job
    torch.set_num_threads(1)
    set_seed(seed)
    net = make_net(n)
    status, epochs = solve(net, omega_of[n], mu, search_epochs)
    if status == "diverged":
        return n, mu, seed, float("inf")
    val = (euler_residual(net, k_val, alpha, delta, beta, d).detach() ** 2).mean().item()
    return n, mu, seed, val if math.isfinite(val) else float("inf")


def final_one(job):
    # one (nodes, mu, seed) at the chosen mu, reseed on diverged, report on the test grid
    n, mu, seed = job
    torch.set_num_threads(1)
    status = "diverged"
    for retries in range(train_params["max_retries"] + 1):
        seed_used = seed + 100 * retries
        set_seed(seed_used)
        net = make_net(n)
        t0 = time.time()
        status, epochs = solve(net, omega_of[n], mu, train_params["num_epochs"])
        seconds = time.time() - t0
        if status != "diverged":
            break

    r_train = euler_residual(net, k_train, alpha, delta, beta, d).detach().abs()
    r_test = euler_residual(net, k_test, alpha, delta, beta, d).detach().abs()
    with torch.no_grad():
        K_hat = net(k_test)
    row = dict(nodes=n, mu=mu, seed=seed, seed_used=seed_used, retries=retries,
               status=status, epochs=epochs,
               train_loss=nan, train_resid_max=r_train.max().item(),
               k_rel_err_max=nan, k_rel_err_min=nan, k_rel_err_median=nan,
               resid_max=r_test.max().item(), resid_min=r_test.min().item(),
               resid_median=r_test.median().item(),
               d=d, beta=beta, n_params=n, seconds=seconds)
    curves = {f"K_{seed}": K_hat.tolist(), f"resid_{seed}": r_test.tolist()}
    return n, row, curves


def save_policies(n, cols):
    with open(policies_path(n), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(cols.keys())
        writer.writerows(zip(*cols.values()))


if __name__ == "__main__":
    import statistics as st
    num_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    num_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    os.makedirs(out_dir, exist_ok=True)

    # phase A: mu search
    print(f"phase A: mu search, {len(node_counts) * len(mu_grid) * num_seeds} fits, {num_workers} workers")
    scores = {}
    jobs_a = [(n, mu, s) for n in node_counts for mu in mu_grid for s in range(num_seeds)]
    with open(search_path, "w", newline="") as fh, mp.get_context("spawn").Pool(num_workers) as pool:
        writer = csv.writer(fh)
        writer.writerow(["nodes", "mu", "seed", "val_resid_ms"])
        for n, mu, seed, val in pool.imap_unordered(search_one, jobs_a):
            writer.writerow([n, mu, seed, val])
            fh.flush()
            scores.setdefault((n, mu), []).append(val)

    # best mu per node count: among the penalties for which every seed converged, the one
    # with the smallest median validation residual; if none converged for every seed,
    # fall back to the smallest median over all penalties
    best_mu = {}
    for n in node_counts:
        by_mu = {mu: st.median(scores[(n, mu)]) for mu in mu_grid}
        converged = [mu for mu in mu_grid if all(math.isfinite(v) for v in scores[(n, mu)])]
        if converged:
            best_mu[n] = min(converged, key=by_mu.get)
        else:
            best_mu[n] = min(by_mu, key=by_mu.get)
            print(f"  nodes {n:2d}: no mu converged for every seed, falling back to the smallest median")
        print(f"  nodes {n:2d}: best mu = {best_mu[n]:g} (median val resid {by_mu[best_mu[n]]:.2e})")
    with open(best_mu_path, "w") as fh:
        json.dump({str(n): best_mu[n] for n in node_counts}, fh, indent=2)

    # phase B: final fits at the chosen mu
    print(f"phase B: final fits at chosen mu, {len(node_counts) * num_seeds} fits")
    jobs_b = [(n, best_mu[n], s) for n in node_counts for s in range(num_seeds)]
    cols = {n: {"k": k_test.tolist(), "K_true": [nan] * len(k_test)} for n in node_counts}
    with open(summary_path, "w", newline="") as fh, mp.get_context("spawn").Pool(num_workers) as pool:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for n, row, curves in pool.imap_unordered(final_one, jobs_b):
            writer.writerow(row)
            fh.flush()
            cols[n].update(curves)
            save_policies(n, cols[n])
            print(f"spline n={row['nodes']:2d} mu={row['mu']:g} seed {row['seed']}  {row['status']:10s}  "
                  f"resid max {row['resid_max']:.2e}  {row['seconds']:5.1f}s")
