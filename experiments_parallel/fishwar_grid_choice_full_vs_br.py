"""Fish war, best-response vs full gradient, grid choice sweep, parallel.

Grid [0.1 x_bar, x_upper] for upper bound x_upper in 0.3, 0.5, 0.7, 0.9. One file in
results/fishwar_deterministic/:
  fishwar_summary_grid_choice_full_vs_br.csv    one row per job
"""

import csv
import os
import sys
import time
import multiprocessing as mp

import torch

from hyperbolic_br.config import train_params
from hyperbolic_br.training import train_with_retries
from hyperbolic_br.fish_war import alpha, beta, x_low, num_x
from hyperbolic_br.fish_war import HarvestNet, stock_grid, closed_form, gee_residual

upper_bounds = [0.3, 0.5, 0.7, 0.9]
width = train_params["width"]

here = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(here, "..", "results", "fishwar_deterministic")
summary_path = os.path.join(out_dir, "fishwar_summary_grid_choice_full_vs_br.csv")

fields = ["x_upper", "gradient", "seed", "seed_used", "retries", "status", "epochs",
          "train_loss", "train_resid_max",
          "c_rel_err_max", "c_rel_err_min", "c_rel_err_median",
          "resid_max", "resid_min", "resid_median",
          "alpha", "beta", "width", "seconds"]


def run_one(job):
    x_upper, gradient, seed = job
    best_response = gradient == "br"
    torch.set_num_threads(1)

    # training grid, 30 points, and test grid, 500 points on [0.1 x_bar, x_upper]
    x_train = stock_grid(x_low, x_upper, num_x)
    x_test = stock_grid(x_low, x_upper, 500)
    c_true = closed_form(x_test, alpha, beta)

    def make_net():
        return HarvestNet(x_low, x_upper, width, train_params["n_hidden"])

    def residual_fn(net):
        return gee_residual(net, x_train, alpha, beta, best_response)

    t0 = time.time()
    net, status, epochs, loss, seed_used, retries = train_with_retries(make_net, residual_fn, seed, train_params)
    seconds = time.time() - t0

    r_train = gee_residual(net, x_train, alpha, beta).detach().abs()
    r_test = gee_residual(net, x_test, alpha, beta).detach().abs()
    with torch.no_grad():
        c_hat = net(x_test)
    rel_err = ((c_hat - c_true).abs() / c_true)

    return dict(x_upper=x_upper, gradient=gradient, seed=seed,
                seed_used=seed_used, retries=retries, status=status, epochs=epochs,
                train_loss=loss, train_resid_max=r_train.max().item(),
                c_rel_err_max=rel_err.max().item(), c_rel_err_min=rel_err.min().item(),
                c_rel_err_median=rel_err.median().item(),
                resid_max=r_test.max().item(), resid_min=r_test.min().item(),
                resid_median=r_test.median().item(),
                alpha=alpha, beta=beta, width=width, seconds=seconds)


def done_jobs():
    if not os.path.exists(summary_path):
        return set()
    with open(summary_path) as fh:
        return {(float(r["x_upper"]), r["gradient"], int(r["seed"])) for r in csv.DictReader(fh)}


if __name__ == "__main__":
    num_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    num_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8

    os.makedirs(out_dir, exist_ok=True)
    jobs = [(x_upper, g, s) for x_upper in upper_bounds for g in ("br", "full") for s in range(num_seeds)]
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
            print(f"upper {row['x_upper']:.1f} {row['gradient']:4s} seed {row['seed']:2d}  {row['status']:10s}  "
                  f"loss {row['train_loss']:.2e}  rel err max {row['c_rel_err_max']:.2e}  {row['seconds']:5.1f}s")
