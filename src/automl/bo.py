"""Bayesian Optimization of (B, activation) with the `bayesian-optimization` package.

Search space seen by the optimizer:
    log2_B      float in [4, 10]          -> B = round(2 ** log2_B) in [16, 1024]
    activation  categorical {relu, sigmoid, tanh}  (package: one-hot + kernel transform)
The log scale matches the GA's encoding (equal resolution per octave) and keeps
the GP's length scale meaningful over three orders of magnitude of B.

The package's default GP (Matern 5/2, alpha = 1e-6, normalize_y=True) treats
every observation as noise-free. Our objective has a measured noise SD, so the
default model interpolates noise; `noise="white"` adds a WhiteKernel whose
noise level is fitted by marginal likelihood (in the normalised y units the
package uses), which is the noise-aware alternative tested in the notebook.
"""

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
from bayes_opt import BayesianOptimization, acquisition
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

from .ga import B_MAX, B_MIN
from .model import ACTIVATIONS

LOG2_MIN, LOG2_MAX = math.log2(B_MIN), math.log2(B_MAX)
PBOUNDS = {"log2_B": (LOG2_MIN, LOG2_MAX), "activation": list(ACTIVATIONS)}


def to_batch(log2_b: float) -> int:
    """Continuous suggestion -> integer batch size in [16, 1024] (clipped against float round-off)."""
    return int(min(max(round(2.0 ** float(log2_b)), B_MIN), B_MAX))


def make_acquisition(kind: str = "ucb", kappa: float = 2.576, xi: float = 0.01, seed: int = 0):
    if kind == "ucb":
        return acquisition.UpperConfidenceBound(kappa=kappa, random_state=seed)
    if kind == "ei":
        return acquisition.ExpectedImprovement(xi=xi, random_state=seed)
    if kind == "poi":
        return acquisition.ProbabilityOfImprovement(xi=xi, random_state=seed)
    raise ValueError(f"unknown acquisition {kind!r}")


@dataclass
class BOHistory:
    """One record per objective evaluation, in order."""

    steps: list = field(default_factory=list)  # dicts: i, log2_B, B, act, target, phase
    config: dict = field(default_factory=dict)

    @property
    def targets(self) -> np.ndarray:
        return np.array([s["target"] for s in self.steps])

    def best_so_far(self) -> np.ndarray:
        return np.maximum.accumulate(self.targets)

    def best(self) -> dict:
        return max(self.steps, key=lambda s: s["target"])

    def to_dict(self) -> dict:
        return {"steps": self.steps, "config": self.config}

    @classmethod
    def from_dict(cls, d: dict) -> "BOHistory":
        return cls(**d)


def make_optimizer(fitness_fn, seed: int = 0, acq: str = "ucb", kappa: float = 2.576, xi: float = 0.01,
                   noise: str = "white", verbose: int = 0):
    """BayesianOptimization over (log2_B, activation) maximising fitness_fn(B, act).

    Returns ``(optimizer, history)``; every call of the black box is appended to
    ``history.steps`` (the package itself only stores the continuous log2_B).
    """
    history = BOHistory(config=dict(seed=seed, acq=acq, kappa=kappa, xi=xi, noise=noise))

    def black_box(log2_B: float, activation: str) -> float:
        B = to_batch(log2_B)
        y = float(fitness_fn(B, activation))
        if not math.isfinite(y):
            y = 0.0
        history.steps.append({"i": len(history.steps), "log2_B": float(log2_B), "B": B, "act": activation, "target": y})
        return y

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Non-float parameters are experimental")
        opt = BayesianOptimization(
            f=black_box, pbounds=PBOUNDS, acquisition_function=make_acquisition(acq, kappa, xi, seed),
            random_state=seed, verbose=verbose, allow_duplicate_points=True,
        )
    if noise == "white":
        opt.set_gp_params(kernel=Matern(nu=2.5) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-6, 1.0)))
    elif noise != "default":
        raise ValueError(f"unknown noise model {noise!r}")
    return opt, history


def features(log2_b, acts) -> np.ndarray:
    """(log2 B, one-hot activation) rows, the representation the package's GP works in."""
    log2_b = np.atleast_1d(np.asarray(log2_b, dtype=float))
    acts = [acts] * len(log2_b) if isinstance(acts, str) else list(acts)
    return np.column_stack([log2_b] + [[float(a == c) for a in acts] for c in ACTIVATIONS])


def known_noise_posterior(steps, noise_sd: float, log2_grid, seed: int = 0):
    """GP posterior with the noise SD *fixed* at a measured value instead of fitted.

    Same kernel family as the package (Matern 5/2 on log2 B + one-hot, normalised y);
    the noise enters as alpha = (noise_sd / std(y))^2 because y is normalised.
    Fitted only on the distinct configurations, each once (repeats carry no new
    information: the objective is deterministic per configuration).
    Returns {activation: (mean, sd)} over log2_grid and the fitted kernel.
    """
    from sklearn.gaussian_process import GaussianProcessRegressor

    seen, rows = set(), []
    for s in steps:
        if (s["B"], s["act"]) not in seen:
            seen.add((s["B"], s["act"]))
            rows.append(s)
    X = features([s["log2_B"] for s in rows], [s["act"] for s in rows])
    y = np.array([s["target"] for s in rows])
    gp = GaussianProcessRegressor(Matern(nu=2.5), alpha=(noise_sd / np.std(y)) ** 2, normalize_y=True,
                                  n_restarts_optimizer=5, random_state=seed).fit(X, y)
    return {a: gp.predict(features(log2_grid, a), return_std=True) for a in ACTIVATIONS}, gp.kernel_


def run_bo(fitness_fn, init_points: int = 8, n_iter: int = 40, seed: int = 0, acq: str = "ucb",
           kappa: float = 2.576, xi: float = 0.01, noise: str = "white", verbose: int = 0):
    """Random initial design (init_points) followed by n_iter acquisition-driven steps."""
    opt, hist = make_optimizer(fitness_fn, seed, acq, kappa, xi, noise, verbose)
    # Warnings (e.g. a GP length scale or noise level stuck at its bound) are
    # recorded, not hidden: they are diagnostics of the surrogate.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opt.maximize(init_points=init_points, n_iter=n_iter)
    hist.config["warnings"] = sorted({str(w.message)[:160] for w in caught})
    hist.config["n_warnings"] = len(caught)
    for k, s in enumerate(hist.steps):
        s["phase"] = "init" if k < init_points else "bo"
    return opt, hist
