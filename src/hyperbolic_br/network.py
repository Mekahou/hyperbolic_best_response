"""Policy network used across the experiments."""

import torch


class PolicyNet(torch.nn.Module):
    # K(k) = softplus(MLP(x)), with x = k rescaled from [a, b] to [-1, 1]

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
        # zero last layer: the net starts flat at K = softplus(0) = log 2
        with torch.no_grad():
            self.last_layer.weight.zero_()
            self.last_layer.bias.zero_()

    def forward(self, k):
        x = 2.0 * (k.reshape(-1, 1) - self.a) / (self.b - self.a) - 1.0
        h = self.hidden(x)
        out = self.last_layer(h)
        K = torch.nn.functional.softplus(out)
        return K[:, 0]


class PolicyNetStochastic(torch.nn.Module):
    # K(k, zeta) = softplus(MLP(x)), with x = (k rescaled to [-1, 1], zeta / (2 sigma_zeta))

    def __init__(self, a, b, sigma_zeta, width, n_hidden, activation=torch.nn.Tanh):
        super().__init__()
        self.a = a
        self.b = b
        self.sigma_zeta = sigma_zeta
        layers = []
        dim_in = 2
        for _ in range(n_hidden):
            layers += [torch.nn.Linear(dim_in, width), activation()]
            dim_in = width
        self.hidden = torch.nn.Sequential(*layers)
        self.last_layer = torch.nn.Linear(width, 1)
        # zero last layer: the net starts flat at K = softplus(0) = log 2
        with torch.no_grad():
            self.last_layer.weight.zero_()
            self.last_layer.bias.zero_()

    def forward(self, k, zeta):
        k_scaled = 2.0 * (k - self.a) / (self.b - self.a) - 1.0
        zeta_scaled = zeta / (2.0 * self.sigma_zeta)
        x = torch.stack([k_scaled, zeta_scaled], dim=1)
        h = self.hidden(x)
        out = self.last_layer(h)
        K = torch.nn.functional.softplus(out)
        return K[:, 0]
