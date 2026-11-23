"""Smoke test, stochastic d = 1, beta = 0.5: Gauss-Newton and Levenberg-Marquardt.

Run:  python experiments/smoke_gn_lm_stoch.py [num_seeds] [num_workers]

stoch_d1_br.py setup (same grid, same seeds) with a small network, 1 hidden layer of 16 or 32
nodes, so the Jacobian of the 140 residuals is cheap. Both methods are run with the full
Jacobian and with the best-response Jacobian (the slope s = dK/dk at k' cut).
  gn  step = least-squares solution of J step = -r (minimum norm), full step, no damping
  lm  step = -(J' J + lam I)^{-1} J' r, lam divided by 3 after an accepted step and
      multiplied by 3 after a rejected one
Success = max relative error vs the closed form below 5 percent on the test grid, 100
capital points at each of the three shock slices, zeta in {0, -1.5 sigma_zeta, +1.5 sigma_zeta}.
Writes results/smoke/smoke_gn_lm_stoch.csv.
"""
import csv
import math
import os
import sys
import time
from multiprocessing import Pool

import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from hyperbolic_br.config import econ_params, grid_params, set_seed
from hyperbolic_br.network import PolicyNetStochastic
from hyperbolic_br.hyperbolic_stochastic import (
    capital_shock_grid, sigma_zeta, gauss_hermite, closed_form, euler_residual)

alpha, delta = econ_params["alpha"], econ_params["delta"]
beta, d = econ_params["beta_medium"], econ_params["d_1"]
rho, sigma = econ_params["rho"], econ_params["sigma"]

sz = sigma_zeta(rho, sigma)
xi, w = gauss_hermite(grid_params["num_gh"])

# training grid, num_k_stoch x num_zeta cartesian (k, zeta)
k_train, zeta_train = capital_shock_grid(alpha, delta, d, grid_params["low_coeff"], grid_params["up_coeff"],
                                         grid_params["num_k_stoch"], grid_params["num_zeta"],
                                         grid_params["n_std_zeta"], rho, sigma)
a, b = float(k_train.min()), float(k_train.max())

# test grid, 100 capital points at each of the three shock slices
k_test = torch.linspace(a, b, 100).repeat(3)
zeta_test = torch.tensor([0.0, -1.5 * sz, 1.5 * sz]).repeat_interleave(100)
K_true = closed_form(k_test, zeta_test, alpha, delta, beta)


def residual(net, k, zeta, best_response=True):
    return euler_residual(net, k, zeta, alpha, delta, beta, d, rho, sigma, xi, w, best_response)

widths = [16, 32]
max_iter = 500
tol = 1e-7        # stop once the loss is below this, the same tolerance as the Adam runs
lam_init = 1e-3
lam_max = 1e12    # lm gives up once the damping passes this


def residual_and_jacobian(net, best_response):
    # residual vector on the training grid and its Jacobian wrt theta, one row per grid point
    params = list(net.parameters())
    r = residual(net, k_train, zeta_train, best_response)
    rows = []
    for i in range(len(r)):
        g = torch.autograd.grad(r[i], params, retain_graph=True)
        rows.append(torch.cat([x.reshape(-1) for x in g]))
    return r.detach(), torch.stack(rows)


def loss_at(net, theta):
    # mean squared residual at the parameter vector theta, the value does not depend on the gradient
    vector_to_parameters(theta, net.parameters())
    return (residual(net, k_train, zeta_train).detach() ** 2).mean().item()


def solve(net, method, best_response):
    # returns (status, iterations, final loss)
    theta = parameters_to_vector(net.parameters()).detach().clone()
    lam = lam_init
    loss = loss_at(net, theta)
    for it in range(max_iter):
        if not math.isfinite(loss):
            return "diverged", it, loss
        if loss < tol:
            return "converged", it, loss
        vector_to_parameters(theta, net.parameters())
        r, J = residual_and_jacobian(net, best_response)
        if not torch.isfinite(J).all():
            return "diverged", it, loss

        if method == "gn":
            step = -torch.linalg.lstsq(J, r.reshape(-1, 1)).solution[:, 0]
            theta = theta + step
            loss = loss_at(net, theta)
        else:
            # raise the damping until a step lowers the loss
            while True:
                A = J.T @ J + lam * torch.eye(J.shape[1])
                step = -torch.linalg.solve(A, J.T @ r)
                new_loss = loss_at(net, theta + step)
                if math.isfinite(new_loss) and new_loss < loss:
                    theta, loss, lam = theta + step, new_loss, lam / 3.0
                    break
                lam = lam * 3.0
                if lam > lam_max:
                    vector_to_parameters(theta, net.parameters())
                    return "stalled", it, loss
    vector_to_parameters(theta, net.parameters())
    status = "converged" if loss < tol else ("max_iter" if math.isfinite(loss) else "diverged")
    return status, max_iter, loss


def run_one(job):
    torch.set_num_threads(1)
    width, method, gradient, seed = job
    set_seed(seed)
    net = PolicyNetStochastic(a, b, sz, width, 1)
    t0 = time.time()
    status, iters, loss = solve(net, method, gradient == "br")
    seconds = time.time() - t0

    with torch.no_grad():
        K_hat = net(k_test, zeta_test)
    rel = (K_hat - K_true).abs() / K_true
    r_test = residual(net, k_test, zeta_test).detach().abs()
    rel_max = rel.max().item()
    ok = int(math.isfinite(rel_max) and rel_max < 0.05)
    return dict(width=width, method=method, gradient=gradient, seed=seed, status=status, iters=iters,
                train_loss=loss, rel_err_max=rel_max, rel_err_median=rel.median().item(),
                resid_median=r_test.median().item(), success=ok, seconds=round(seconds, 1))


if __name__ == "__main__":
    num_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    num_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 3

    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "..", "results", "smoke", "smoke_gn_lm_stoch.csv")
    jobs = [(wd, m, g, s) for wd in widths for m in ("gn", "lm") for g in ("br", "full") for s in range(num_seeds)]
    rows = []
    with Pool(num_workers) as pool, open(out, "w", newline="") as fh:
        writer = None
        for row in pool.imap_unordered(run_one, jobs):
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
                writer.writeheader()
            writer.writerow(row)
            fh.flush()
            rows.append(row)
            print(f"width {row['width']:2d} {row['method']} {row['gradient']:4s} seed {row['seed']:2d}  "
                  f"{row['status']:9s}  it {row['iters']:3d}  loss {row['train_loss']:.1e}  "
                  f"maxrel {row['rel_err_max']:.2e}  ok {row['success']}  {row['seconds']}s", flush=True)

    print()
    for wd in widths:
        for m in ("gn", "lm"):
            for g in ("br", "full"):
                r = [x for x in rows if (x["width"], x["method"], x["gradient"]) == (wd, m, g)]
                n_conv = sum(x["status"] == "converged" for x in r)
                print(f"width {wd:2d} {m} {g:4s}: success {sum(x['success'] for x in r)}/{len(r)}, "
                      f"reached tol {n_conv}/{len(r)}")
