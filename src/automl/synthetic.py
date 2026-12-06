"""Cheap synthetic fitness landscapes with a known optimum (GA validation).

They take the same arguments as the real objective, fitness(B, activation),
and return values in a narrow band near 1 (like real validation F1 scores),
so the GA can be run hundreds of times in seconds.
"""

import math

import numpy as np

from .ga import B_MAX, B_MIN


def peak(B_opt: float = 96, act_opt: str = "relu", width: float = 1.0, low: float = 0.90, high: float = 0.98):
    """Smooth single peak in log2(B), scaled by an activation level.

    f = low + (high - low) * level(act) * exp(-(log2 B - log2 B_opt)^2 / (2 width^2));
    the global optimum is (B_opt, act_opt) with f = high.
    """
    others = [a for a in ("relu", "sigmoid", "tanh") if a != act_opt]
    level = {act_opt: 1.0, others[0]: 0.85, others[1]: 0.6}

    def f(B: int, act: str) -> float:
        g = math.exp(-((math.log2(B) - math.log2(B_opt)) ** 2) / (2 * width**2))
        return low + (high - low) * level[act] * g

    f.optimum = (int(B_opt), act_opt)
    return f


def flat(value: float = 0.95):
    """No signal at all: every configuration has the same fitness."""

    def f(B: int, act: str) -> float:
        return value

    return f


def noisy(base, sigma: float, seed: int = 0):
    """base + Gaussian noise that is fixed per (B, act) (deterministic, like seeded training)."""

    def f(B: int, act: str) -> float:
        rng = np.random.default_rng([seed, int(B), "relu sigmoid tanh".split().index(act)])
        return base(B, act) + sigma * rng.standard_normal()

    f.optimum = getattr(base, "optimum", None)
    return f


def log_distance(B1: float, B2: float) -> float:
    """|log2 B1 - log2 B2| (distance between batch sizes in octaves)."""
    return abs(math.log2(B1) - math.log2(B2))


assert B_MIN == 16 and B_MAX == 1024
