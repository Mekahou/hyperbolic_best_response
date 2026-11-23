"""Deterministic quasi-geometric growth model, experiment 1."""

import torch


def k_bar(alpha, delta, d):
    # steady state of the geometric (beta = 1) model, used to center the grid
    # a present-biased agent saves less and settles below this
    return ((1.0 / delta - 1.0 + d) / alpha) ** (1.0 / (alpha - 1.0))


def capital_grid(alpha, delta, d, low_coeff, up_coeff, num_k):
    # equally spaced capital points on [low_coeff * k_bar, up_coeff * k_bar]
    kb = k_bar(alpha, delta, d)
    return torch.linspace(low_coeff * kb, up_coeff * kb, num_k)


def f(k, alpha):
    # Cobb-Douglas production
    return k ** alpha


def f_prime(k, alpha):
    # marginal product of capital
    return alpha * k ** (alpha - 1.0)


def closed_form(k, alpha, delta, beta):
    # exact capital policy, log utility and d = 1 only
    return ( alpha * beta * delta / (1.0 - alpha * delta * (1.0 - beta)) )* (k ** alpha)


def consumption(net, k, alpha, d):
    # budget constraint, c = f(k) + (1 - d) k - K(k)
    return f(k, alpha) + (1.0 - d) * k - net(k)


def euler_residual(net, k, alpha, delta, beta, d, best_response=True):
    # generalized Euler residual, at every point of k
    k_next = net(k)
    c = consumption(net, k, alpha, d)
    c_next = consumption(net, k_next, alpha, d)

    # s = dK/dk evaluated at k', the future self's marginal propensity to invest
    if best_response:
        # best-response gradient: the value of s enters, its gradient is cut
        k_in = k_next.detach().requires_grad_(True)
        # sum trick: sum them up and thn calculate the gradient wrt to each element of k_in
        s, = torch.autograd.grad(net(k_in).sum(), k_in)
        s = s.detach()
    else:
        # full gradient: s is differentiated through theta and through k'
        s, = torch.autograd.grad(net(k_next).sum(), k_next, create_graph=True)

    return delta * (c / c_next) * (beta * (1.0 - d + f_prime(k_next, alpha)) + (1.0 - beta) * s) - 1.0
