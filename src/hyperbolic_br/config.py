"""Configuration: numerical setup and parameters for the hyperbolic BR experiments."""

import random

import numpy as np
import torch


DTYPE = torch.float64 # setting to float 64 across every experiment
torch.set_default_dtype(DTYPE)


def set_seed(seed):
    #Seed Python, NumPy, and torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)



econ_params = {
    "alpha": 0.36,   # capital share
    "delta": 0.95,   # long-run discount factor
    "beta_low": 0.25,     # low present bias, robustness
    "beta_medium": 0.5,   # present bias, main case
    "beta_high": 0.75,    # high present bias, robustness
    "d_1": 1.0,      # full depreciation, closed form 
    "d_not_1": 0.1,  # partial depreciation, no closed form
    "rho": 0.95,     # shock persistence, stochastic only
    "sigma": 0.01,   # shock std dev, stochastic only
}


# capital grid is [low_coeff * k_bar, up_coeff * k_bar]
# stochastic case uses a capital x shock grid
grid_params = {
    "low_coeff": 0.1,
    "up_coeff": 1.0,
    "num_k_det": 30,     # number capital points, deterministic
    "num_k_stoch": 20,   # number capital points, stochastic
    "num_zeta": 7,       # number shock points
    "n_std_zeta": 2.0,   # shock grid spans +/- this many ergodic std devs
    "num_gh": 7,         # Gauss-Hermite nodes for the expectation
}


# network and optimizer, shared across experiments
train_params = {
    "width": 128,         # number of nodes per hidden layer
    "n_hidden": 2,        # number of hidden layers
    "num_epochs": 20001,
    "lr": 1e-3,           # Adam learning rate
    "step_size": 100,     # StepLR: multiply lr by lr_gamma every step_size epochs
    "lr_gamma": 0.99,     # StepLR decay rate
    "tol": 1e-7,          # stop early once the loss is below this
    "loss_max": 1e-5,     # reject a solve whose final loss is above this, retry with seed + 100
    "max_retries": 5,     # at most this many retries, seed + 100, + 200, ...
}
