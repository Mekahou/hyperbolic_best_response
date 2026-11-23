"""Great fish war of Levhari and Mirman (1980), two countries, symmetric equilibrium, experiment 3."""

import torch


# calibration, one cell only
alpha = 0.36   # stock regrowth, x' = y^alpha
beta = 0.95    # discount factor, common to both countries

# stock grid [0.1 x_bar, x_bar], x_bar is the steady state of the planner solution,
# which lies above the equilibrium steady state
x_bar = (alpha * beta) ** (alpha / (1.0 - alpha))
x_low = 0.1 * x_bar    # strictly positive, the residual is 0/0 at x = 0
num_x = 30             # number of training points


class HarvestNet(torch.nn.Module):
    # c(x) = x sigmoid(MLP(z)) / 2, with z = x rescaled from [a, b] to [-1, 1]
    # the sigmoid keeps c in (0, x / 2), so the stock left in the water y = x - 2 c stays positive

    def __init__(self, a, b, width, n_hidden, activation=torch.nn.Tanh):
        super().__init__()
        self.a = a
        self.b = b
        layers = []
        dim_in = 1
        for _ in range(n_hidden):
            layers += [torch.nn.Linear(dim_in, width), activation()]
            dim_in = width
        self.hidden = torch.nn.Sequential(*layers)
        self.last_layer = torch.nn.Linear(width, 1)
        # zero last layer: the net starts at the constant share sigmoid(0) / 2 = 1 / 4
        with torch.no_grad():
            self.last_layer.weight.zero_()
            self.last_layer.bias.zero_()

    def forward(self, x):
        z = 2.0 * (x.reshape(-1, 1) - self.a) / (self.b - self.a) - 1.0
        h = self.hidden(z)
        out = self.last_layer(h)
        c = x.reshape(-1, 1) * torch.sigmoid(out) / 2.0
        return c[:, 0]


def stock_grid(x_low, x_high, num_x):
    # equally spaced stock points on [x_low, x_high]
    return torch.linspace(x_low, x_high, num_x)


def kappa(alpha, beta):
    # equilibrium catch share, c(x) = kappa x, log utility
    return (1.0 - alpha * beta) / (2.0 - alpha * beta)


def closed_form(x, alpha, beta):
    # exact catch policy
    return kappa(alpha, beta) * x


def gee_residual(net, x, alpha, beta, best_response=True):
    # generalized Euler residual, unit-free, at every point of x
    c = net(x)
    y = x - 2.0 * c
    x_next = y ** alpha
    c_next = net(x_next)

    # s = dc/dx evaluated at x', the rival's marginal catch out of tomorrow's stock
    if best_response:
        # best-response gradient: the value of s enters, its gradient is cut
        x_in = x_next.detach().requires_grad_(True)
        s, = torch.autograd.grad(net(x_in).sum(), x_in)
        s = s.detach()
    else:
        # full gradient: s is differentiated through theta and through x'
        s, = torch.autograd.grad(net(x_next).sum(), x_next, create_graph=True)

    return alpha * beta * (c / c_next) * y ** (alpha - 1.0) * (1.0 - s) - 1.0
