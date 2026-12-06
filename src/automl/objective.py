"""The black-box objective shared by the Genetic Algorithm and Bayesian Optimization.

    objective(B, activation) = validation macro-F1 at convergence

of the MLP trained with mini-batch SGD (batch size B, fixed learning rate) until
the validation F1 has not improved for `patience` evaluations (one evaluation
every `eval_every` SGD updates), averaged over `n_seeds` training seeds.

The seed-to-seed standard deviation of one run (about 0.0026 F1) is of the
same size as the differences between configurations, so a single-seed
objective lets the search select on noise; averaging n seeds divides the noise
SD by sqrt(n). Every evaluation is
stored in a JSON cache keyed by (activation, B, repetition); the cache file name
contains a fingerprint of the training code, the protocol and the data split,
so changing any of them can never silently reuse stale results.
"""

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .ga import B_MAX, B_MIN
from .model import ACTIVATIONS
from .train import train_model

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "checkpoints"


@dataclass(frozen=True)
class Protocol:
    lr: float = 0.3
    eval_every: int = 500      # SGD updates between two validation evaluations
    patience: int = 10         # evaluations without improvement -> converged
    max_steps: int = 60_000    # update cap (logged as hit_cap)
    hidden: int = 128


def code_fingerprint() -> str:
    h = hashlib.sha256()
    for name in ("data.py", "model.py", "train.py"):
        h.update((Path(__file__).parent / name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def validate_config(batch_size, activation) -> tuple[int, str]:
    """Reject anything outside the search space (BO and GA must map into it themselves)."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)):
        raise TypeError(f"batch size must be an integer, got {batch_size!r}")
    if not B_MIN <= batch_size <= B_MAX:
        raise ValueError(f"batch size {batch_size} outside [{B_MIN}, {B_MAX}]")
    if activation not in ACTIVATIONS:
        raise ValueError(f"activation must be one of {ACTIVATIONS}, got {activation!r}")
    return int(batch_size), activation


class Objective:
    """Callable objective(B, act) -> validation macro-F1, with a persistent cache.

    The training seed is derived from (base_seed, B, act, rep), so the same
    configuration always gives the same score (needed for the GA memo and for
    reproducibility); `rep` > 0 gives independent repetitions (noise tests).
    """

    def __init__(self, data, protocol: Protocol = Protocol(), device="cuda", base_seed: int = 0,
                 cache_dir: Path | None = CACHE_DIR, name: str = "evals", n_seeds: int = 3):
        if n_seeds < 1:
            raise ValueError("n_seeds must be >= 1")
        self.data, self.protocol, self.device, self.base_seed = data, protocol, device, base_seed
        self.n_seeds = n_seeds
        split = hashlib.sha256(np.asarray(data.idx_val).tobytes()).hexdigest()[:8]
        key = json.dumps([asdict(protocol), base_seed, split, code_fingerprint()])
        self.tag = hashlib.sha256(key.encode()).hexdigest()[:10]
        self.path = None if cache_dir is None else Path(cache_dir) / f"{name}_{self.tag}.json"
        self.cache: dict[str, dict] = {}
        if self.path is not None and self.path.exists():
            self.cache = json.loads(self.path.read_text())["evals"]
        self.calls: list[tuple[int, str]] = []  # every request, in order
        self.n_trainings = 0                     # cache misses (actual training runs)

    def seed_for(self, batch_size: int, activation: str, rep: int = 0) -> int:
        ss = np.random.SeedSequence([self.base_seed, batch_size, ACTIVATIONS.index(activation), rep])
        return int(ss.generate_state(1)[0])

    def evaluate(self, batch_size, activation, rep: int = 0) -> dict:
        batch_size, activation = validate_config(batch_size, activation)
        self.calls.append((batch_size, activation))
        k = f"{activation}|{batch_size}|{rep}"
        if k not in self.cache:
            p = self.protocol
            r = train_model(self.data, batch_size, activation, lr=p.lr, eval_every=p.eval_every,
                            patience=p.patience, max_steps=p.max_steps, hidden=p.hidden,
                            seed=self.seed_for(batch_size, activation, rep), device=self.device)
            self.cache[k] = {
                "B": batch_size, "act": activation, "rep": rep, "val_f1": r.best_val_f1,
                "best_step": r.best_step, "steps_run": r.steps_run, "steps_per_epoch": r.steps_per_epoch,
                "best_epoch": r.best_epoch, "epochs_run": r.epochs_run, "hit_cap": r.hit_cap,
                "diverged": r.diverged, "seconds": r.seconds,
                "val_curve": [round(v, 5) for v in r.history["val_f1"]],
                "loss_curve": [round(v, 5) for v in r.history["eval_loss"]],
            }
            self.n_trainings += 1
            self._save()
        return self.cache[k]

    def evaluate_mean(self, batch_size, activation) -> dict:
        """Mean over the seeds rep = 0 .. n_seeds-1 (each seed is cached on its own)."""
        recs = [self.evaluate(batch_size, activation, rep=r) for r in range(self.n_seeds)]
        f1 = np.array([r["val_f1"] for r in recs])
        return {"B": int(batch_size), "act": activation, "val_f1": float(f1.mean()),
                "sd": float(f1.std(ddof=1)) if len(f1) > 1 else 0.0, "reps": f1.tolist(),
                "best_epoch": float(np.mean([r["best_epoch"] for r in recs])), "records": recs}

    def with_seeds(self, n_seeds: int) -> "Objective":
        """Same cache and protocol, different number of averaged seeds."""
        other = object.__new__(Objective)
        other.__dict__.update(self.__dict__)
        other.n_seeds = n_seeds
        other.calls = []
        return other

    def __call__(self, batch_size, activation) -> float:
        return self.evaluate_mean(batch_size, activation)["val_f1"]

    def _save(self):
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"protocol": asdict(self.protocol), "base_seed": self.base_seed,
                                   "code": code_fingerprint(), "evals": self.cache}))
        os.replace(tmp, self.path)
