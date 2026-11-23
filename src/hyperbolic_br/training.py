"""Shared training loop: full-batch Adam on the mean squared residual."""

import math

import torch

from hyperbolic_br.config import set_seed


def train(net, residual_fn, train_params):
    # residual_fn(net) returns the residual vector on the training grid
    # returns (status, epochs_run, final_loss)
    opt = torch.optim.Adam(net.parameters(), lr=train_params["lr"])
    sched = torch.optim.lr_scheduler.StepLR(
        opt, step_size=train_params["step_size"], gamma=train_params["lr_gamma"]
    )

    status = "max_epochs"
    for epoch in range(train_params["num_epochs"]):
        opt.zero_grad()
        r = residual_fn(net)
        loss = (r**2).mean()
        loss_val = loss.item()

        # a non-finite loss means the run diverged, keep the pre-step parameters
        if not math.isfinite(loss_val):
            status = "diverged"
            break

        loss.backward()
        opt.step()
        sched.step()

        if loss_val < train_params["tol"]:
            status = "converged"
            break

    return status, epoch + 1, loss_val


def train_with_retries(make_net, residual_fn, seed, train_params):
    # If the train_loss is > loss_max, then  it restart the seeds
    # up to max_trie, and if failed it gives the last tried seed
    for retries in range(train_params["max_retries"] + 1):
        seed_used = seed + 100 * retries
        set_seed(seed_used)
        net = make_net()
        status, epochs, loss = train(net, residual_fn, train_params)
        if status != "diverged" and loss <= train_params["loss_max"]:
            break

    return net, status, epochs, loss, seed_used, retries
