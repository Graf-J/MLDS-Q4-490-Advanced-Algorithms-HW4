"""One-hidden-layer MLP whose hidden activation is the tuned hyperparameter."""

import torch
from torch import nn

from .data import N_CLASSES, N_PIXELS

ACTIVATIONS = ("relu", "sigmoid", "tanh")
_ACT = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}


class MLP(nn.Module):
    """784 -> hidden -> activation -> 10 logits (PyTorch default initialisation)."""

    def __init__(self, activation: str = "relu", hidden: int = 128):
        super().__init__()
        if activation not in _ACT:
            raise ValueError(f"activation must be one of {ACTIVATIONS}, got {activation!r}")
        self.activation = activation
        self.net = nn.Sequential(
            nn.Linear(N_PIXELS, hidden), _ACT[activation](), nn.Linear(hidden, N_CLASSES)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
