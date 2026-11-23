"""Smoke test, deterministic d = 1: does freezing tomorrow's saving level too change BR?

Three arms, same seeds, same setup as the paper's Figure 1 (det_d1_full_vs_br.py):
  full       differentiate everything
  br         paper's best response: freeze s = dK/dk at k' (value in, gradient cut)
  br_level   also freeze tomorrow's rule inside C(k'): K(k') is evaluated with
             detached parameters, so the gradient flows through k' (today's choice)
             but not through tomorrow's rule
Success = max relative error vs the closed form below 5 percent on the test grid.
"""
import csv
import sys
import time
from multiprocessing import Pool

import torch
from torch.func import functional_call

from hyperbolic_br.config import econ_params, grid_params, train_params
from hyperbolic_br.network import PolicyNet
from hyperbolic_br.training import train_with_retries
from hyperbolic_br.hyperbolic_deterministic import (capital_grid, closed_form, consumption,
                                                     euler_residual, f, f_prime)

alpha, delta = econ_params["alpha"], econ_params["delta"]
beta, d = econ_params["beta_medium"], econ_params["d_1"]
k_train = capital_grid(alpha, delta, d, grid_params["low_coeff"], grid_params["up_coeff"], grid_params["num_k_det"])
k_test = capital_grid(alpha, delta, d, grid_params["low_coeff"], grid_params["up_coeff"], 500)
a, b = float(k_train[0]), float(k_train[-1])
K_true = closed_form(k_test, alpha, delta, beta)


def residual_br_level(net, k):
    # best response with tomorrow's level frozen too
    k_next = net(k)
    c = consumption(net, k, alpha, d)
    frozen = {n: p.detach() for n, p in net.named_parameters()}
    K_next_frozen = functional_call(net, frozen, (k_next,))      # depends on theta only via k'
    c_next = f(k_next, alpha) + (1.0 - d) * k_next - K_next_frozen
    k_in = k_next.detach().requires_grad_(True)
    s, = torch.autograd.grad(net(k_in).sum(), k_in)
    s = s.detach()
    return delta * (c / c_next) * (beta * (1.0 - d + f_prime(k_next, alpha)) + (1.0 - beta) * s) - 1.0


def run_one(job):
    torch.set_num_threads(1)
    arm, seed = job
    def make_net():
        return PolicyNet(a, b, train_params["width"], train_params["n_hidden"])
    if arm == "full":
        rfn = lambda net: euler_residual(net, k_train, alpha, delta, beta, d, best_response=False)
    elif arm == "br":
        rfn = lambda net: euler_residual(net, k_train, alpha, delta, beta, d, best_response=True)
    else:
        rfn = lambda net: residual_br_level(net, k_train)
    t0 = time.time()
    net, status, epochs, loss, seed_used, retries = train_with_retries(make_net, rfn, seed, train_params)
    with torch.no_grad():
        K_hat = net(k_test)
    rel = ((K_hat - K_true).abs() / K_true)
    r_test = euler_residual(net, k_test, alpha, delta, beta, d).detach().abs()
    return dict(arm=arm, seed=seed, seed_used=seed_used, retries=retries, status=status, epochs=epochs,
                train_loss=loss, rel_err_max=rel.max().item(), rel_err_median=rel.median().item(),
                resid_median=r_test.median().item(), success=int(rel.max().item() < 0.05),
                seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    out = sys.argv[2]
    jobs = [(arm, s) for arm in ("full", "br", "br_level") for s in range(n_seeds)]
    with Pool(8) as pool, open(out, "w", newline="") as fh:
        w = None
        for row in pool.imap_unordered(run_one, jobs):
            if w is None:
                w = csv.DictWriter(fh, fieldnames=list(row.keys())); w.writeheader()
            w.writerow(row); fh.flush()
            print(f"{row['arm']:9s} seed {row['seed']:2d}  {row['status']:10s}  ep {row['epochs']:6d}  "
                  f"loss {row['train_loss']:.1e}  maxrel {row['rel_err_max']:.2e}  "
                  f"ok {row['success']}  {row['seconds']}s", flush=True)
    rows = list(csv.DictReader(open(out)))
    for arm in ("full", "br", "br_level"):
        r = [x for x in rows if x["arm"] == arm]
        print(f"== {arm:9s}: success {sum(int(x['success']) for x in r)}/{len(r)}")
