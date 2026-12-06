"""Brute-force reference landscape: the objective on a grid of configurations.

3 activations x 7 batch sizes (powers of two, 16 ... 1024) x n_reps seeds.
It is the ground truth both search algorithms are checked against (does the
GA / BO winner lie within the seed noise of the grid optimum?).
"""

import numpy as np

from .model import ACTIVATIONS

GRID_B = (16, 32, 64, 128, 256, 512, 1024)


def grid_landscape(objective, batch_sizes=GRID_B, activations=ACTIVATIONS, n_reps: int = 1, progress: bool = False):
    """Returns dict with arrays mean/std of shape (len(activations), len(batch_sizes)) and the records."""
    scores = np.zeros((len(activations), len(batch_sizes), n_reps))
    records = {}
    for a, act in enumerate(activations):
        for b, B in enumerate(batch_sizes):
            for r in range(n_reps):
                rec = objective.evaluate(B, act, rep=r)
                scores[a, b, r] = rec["val_f1"]
                records[(act, B, r)] = rec
                if progress:
                    print(f"{act:7s} B={B:4d} rep={r}  F1={rec['val_f1']:.4f}  steps={rec['steps_run']}  {rec['seconds']:.0f}s", flush=True)
    return {
        "activations": list(activations), "batch_sizes": list(batch_sizes),
        "scores": scores, "mean": scores.mean(-1), "std": scores.std(-1, ddof=1) if n_reps > 1 else np.zeros(scores.shape[:2]),
        "records": records,
    }
