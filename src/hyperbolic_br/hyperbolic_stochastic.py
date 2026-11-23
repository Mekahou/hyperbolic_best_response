"""Stochastic quasi-geometric growth model, experiment 2."""

import math

import numpy as np
import torch

from hyperbolic_br.hyperbolic_deterministic import k_bar, f, f_prime


def sigma_zeta(rho, sigma):
    # ergodic standard deviation of the AR(1) shock zeta
    return sigma / math.sqrt(1.0 - rho ** 2)


def shock_grid(k_points, num_zeta, n_std_zeta, rho, sigma):
    # cartesian grid of the given capital points and equally spaced shocks, two flat tensors
    # zeta equally spaced on +/- n_std_zeta ergodic std devs of the shock
    sz = sigma_zeta(rho, sigma)
    gz = torch.linspace(-n_std_zeta * sz, n_std_zeta * sz, num_zeta)
    KK, ZZ = torch.meshgrid(k_points, gz, indexing="ij")
    return KK.reshape(-1), ZZ.reshape(-1)


def capital_shock_grid(alpha, delta, d, low_coeff, up_coeff, num_k, num_zeta, n_std_zeta, rho, sigma):
    # cartesian (k, zeta) training grid, k equally spaced on [low_coeff * k_bar, up_coeff * k_bar]
    kb = k_bar(alpha, delta, d)
    gk = torch.linspace(low_coeff * kb, up_coeff * kb, num_k)
    return shock_grid(gk, num_zeta, n_std_zeta, rho, sigma)


def gauss_hermite(num_gh):
    # Gauss-Hermite nodes and normalized weights (sum to one) for the shock expectation
    xi, w = np.polynomial.hermite.hermgauss(num_gh)
    return torch.tensor(xi), torch.tensor(w / np.pi ** 0.5)


def consumption(net, k, zeta, alpha, d):
    # budget constraint, c = exp(zeta) f(k) + (1 - d) k - K(k, zeta)
    return torch.exp(zeta) * f(k, alpha) + (1.0 - d) * k - net(k, zeta)


def closed_form(k, zeta, alpha, delta, beta):
    # exact capital policy, log utility and d = 1 only
    return (alpha * beta * delta / (1.0 - alpha * delta * (1.0 - beta))) * torch.exp(zeta) * k ** alpha


def euler_residual(net, k, zeta, alpha, delta, beta, d, rho, sigma, xi, w, best_response=True):
    # generalized Euler residual on the (k, zeta) grid
    # the expectation over zeta' is Gauss-Hermite, zeta'_m = rho zeta + sqrt(2) sigma xi_m
    # xi: Gauss-Hermite nodes 
    M = xi.shape[0]
    c = consumption(net, k, zeta, alpha, d)
    k_next = net(k, zeta)

    # one row of shock nodes per grid point, k' does not depend on zeta'
    zeta_next = (rho * zeta.reshape(-1, 1)) + (math.sqrt(2.0) * sigma * xi.reshape(1, -1))
    k_next_flat = k_next.repeat_interleave(M)
    zeta_next_flat = zeta_next.reshape(-1)

    # one forward pass at (k', zeta') feeds both tomorrow's consumption and s = dK/dk'
    K_next = net(k_next_flat, zeta_next_flat)
    c_next = (torch.exp(zeta_next_flat) * f(k_next_flat, alpha) + (1.0 - d) * k_next_flat - K_next).reshape(-1, M)

    # s = dK/dk evaluated at (k', zeta'), the future self's marginal propensity to invest
    # best-response cuts its gradient, full gradient keeps it in the graph
    s, = torch.autograd.grad(K_next.sum(), k_next_flat, create_graph=not best_response, retain_graph=True)
    if best_response:
        s = s.detach()
    s = s.reshape(-1, M)

    fp = f_prime(k_next, alpha).reshape(-1, 1)
    integrand = (c.reshape(-1, 1) / c_next) * (beta * (1.0 - d + torch.exp(zeta_next) * fp) + (1.0 - beta) * s)
    return delta * (integrand @ w) - 1.0
