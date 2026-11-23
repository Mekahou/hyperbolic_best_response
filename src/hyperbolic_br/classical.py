"""Classical approximating families: ordinary polynomials, Chebyshev, cubic splines.

Same interface as the policy networks, so they drop into the shared training loop
and the deterministic Euler residual with only the family swapped. All three are
linear in their parameters. The polynomials use the affine state scaling
x = 2 (k - a) / (b - a) - 1, the same normalization as the network; the spline takes
the parameters to be the policy values at fixed nodes. Consumption comes from the
budget constraint (K-only), so a policy that turns negative is left as is, not clamped.
"""

import torch


class MonomialPolicy(torch.nn.Module):
    # K(k) = sum_{i=0}^{degree} theta_i x^i, with x = k rescaled from [a, b] to [-1, 1]

    def __init__(self, a, b, degree):
        super().__init__()
        self.a = a
        self.b = b
        self.degree = degree
        self.theta = torch.nn.Parameter(torch.zeros(degree + 1))

    def forward(self, k):
        x = 2.0 * (k.reshape(-1) - self.a) / (self.b - self.a) - 1.0
        basis = torch.stack([x ** i for i in range(self.degree + 1)], dim=1)
        return basis @ self.theta


class ChebyshevPolicy(torch.nn.Module):
    # K(k) = sum_{j=0}^{degree} theta_j T_j(x), Chebyshev basis of the first kind

    def __init__(self, a, b, degree):
        super().__init__()
        self.a = a
        self.b = b
        self.degree = degree
        self.theta = torch.nn.Parameter(torch.zeros(degree + 1))

    def forward(self, k):
        x = 2.0 * (k.reshape(-1) - self.a) / (self.b - self.a) - 1.0
        cols = [torch.ones_like(x), x]
        for _ in range(2, self.degree + 1):
            cols.append(2.0 * x * cols[-1] - cols[-2])
        basis = torch.stack(cols[:self.degree + 1], dim=1)
        return basis @ self.theta


def _spline_moments(nodes, y):
    # natural cubic spline second derivatives (moments) at the nodes, M_1 = M_n = 0
    # linear in the node values y, from continuity of the first derivative
    h = nodes[1:] - nodes[:-1]
    main = 2.0 * (h[:-1] + h[1:])
    A = torch.diag(main) + torch.diag(h[1:-1], -1) + torch.diag(h[1:-1], 1)
    slope = (y[1:] - y[:-1]) / h
    m = torch.linalg.solve(A, 6.0 * (slope[1:] - slope[:-1]))
    zero = torch.zeros(1, dtype=y.dtype)
    return torch.cat([zero, m, zero])


class SplinePolicy(torch.nn.Module):
    # natural cubic spline through fixed nodes, the parameters are the node values

    def __init__(self, nodes):
        super().__init__()
        nodes = torch.as_tensor(nodes, dtype=torch.get_default_dtype())
        self.register_buffer("nodes", nodes)
        self.n = nodes.shape[0]
        self.theta = torch.nn.Parameter(torch.zeros(self.n))

    def forward(self, k):
        y, nodes = self.theta, self.nodes
        M = _spline_moments(nodes, y)
        kq = k.reshape(-1)
        i = torch.clamp(torch.searchsorted(nodes, kq, right=True) - 1, 0, self.n - 2)
        h = nodes[i + 1] - nodes[i]
        dk = kq - nodes[i]
        b = (y[i + 1] - y[i]) / h - h * (2.0 * M[i] + M[i + 1]) / 6.0
        return y[i] + b * dk + 0.5 * M[i] * dk ** 2 + (M[i + 1] - M[i]) / (6.0 * h) * dk ** 3


def sobolev_matrix(nodes):
    # Omega with theta^T Omega theta = integral (K''(k))^2 dk for the cubic spline,
    # a quadratic penalty on curvature (the moments are a linear map of the node values)
    nodes = torch.as_tensor(nodes, dtype=torch.get_default_dtype())
    n = nodes.shape[0]
    h = nodes[1:] - nodes[:-1]
    # L maps node values to moments M = L y (M_1 = M_n = 0)
    S = torch.zeros(n - 1, n)                 # slopes
    for i in range(n - 1):
        S[i, i] = -1.0 / h[i]
        S[i, i + 1] = 1.0 / h[i]
    R = torch.zeros(n - 2, n - 1)             # 6 * (slope difference)
    for j in range(n - 2):
        R[j, j] = -6.0
        R[j, j + 1] = 6.0
    main = 2.0 * (h[:-1] + h[1:])
    A = torch.diag(main) + torch.diag(h[1:-1], -1) + torch.diag(h[1:-1], 1)
    P = torch.zeros(n, n - 2)                 # pad the interior moments with the zero ends
    P[1:n - 1, :] = torch.eye(n - 2)
    L = P @ torch.linalg.solve(A, R @ S)
    # penalty quadratic in the moments: sum_i h_i/3 (M_i^2 + M_i M_{i+1} + M_{i+1}^2)
    G = torch.zeros(n, n)
    for i in range(n - 1):
        G[i, i] += h[i] / 3.0
        G[i + 1, i + 1] += h[i] / 3.0
        G[i, i + 1] += h[i] / 6.0
        G[i + 1, i] += h[i] / 6.0
    return L.T @ G @ L


def feasible_init(net, resources_min):
    # feasible start: constant policy at half the smallest resources, plus a 10 percent
    # per-seed perturbation, so consumption is positive at the start. For the spline the
    # level goes into every node value, for a polynomial into the constant coefficient.
    level = 0.5 * resources_min
    with torch.no_grad():
        noise = 0.1 * level * (2.0 * torch.rand(net.theta.shape) - 1.0)
        if hasattr(net, "nodes"):
            net.theta.copy_(level + noise)
        else:
            noise[0] = noise[0] + level
            net.theta.copy_(noise)
