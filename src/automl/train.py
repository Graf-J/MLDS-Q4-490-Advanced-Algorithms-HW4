"""Mini-batch SGD training with early stopping on the validation macro-F1.

The data lives on the device as two tensors; batches are index slices of a
per-epoch permutation drawn from a seeded CPU generator, so a run is fully
determined by its seed. The last, smaller batch of an epoch is kept, so every
training sample is used exactly once per epoch for every batch size.
"""

import copy
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .data import N_CLASSES
from .model import MLP


def confusion_matrix(y_true, y_pred, n_classes: int = N_CLASSES) -> np.ndarray:
    y_true = np.asarray(torch.as_tensor(y_true).cpu(), dtype=np.int64)
    y_pred = np.asarray(torch.as_tensor(y_pred).cpu(), dtype=np.int64)
    return np.bincount(n_classes * y_true + y_pred, minlength=n_classes**2).reshape(n_classes, n_classes)


def macro_f1(y_true, y_pred, n_classes: int = N_CLASSES) -> float:
    """Unweighted mean of the per-class F1 = 2TP / (2TP + FP + FN).

    Averaged over the classes that occur in y_true or y_pred (as sklearn does);
    a class that is predicted but never present gets F1 = 0.
    """
    cm = confusion_matrix(y_true, y_pred, n_classes)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    present = (tp + fp + fn) > 0
    f1 = 2 * tp[present] / (2 * tp[present] + fp[present] + fn[present])
    return float(f1.mean())


def epoch_batches(n: int, batch_size: int, gen: torch.Generator, device="cpu"):
    """Shuffled index batches covering all n samples once (last batch may be smaller).

    The permutation is drawn on the CPU (seeded, device independent) and moved to
    the device once per epoch.
    """
    perm = torch.randperm(n, generator=gen).to(device)
    return list(torch.split(perm, batch_size))


@torch.no_grad()
def predict(model: torch.nn.Module, x: torch.Tensor, chunk: int = 8192) -> torch.Tensor:
    model.eval()
    out = torch.cat([model(x[i : i + chunk]).argmax(1) for i in range(0, len(x), chunk)])
    model.train()
    return out


@dataclass
class TrainResult:
    best_val_f1: float          # fitness: best validation macro-F1 (0 if diverged)
    best_step: int              # SGD update at which best_val_f1 was measured
    steps_run: int
    epochs_run: float           # steps_run / updates per epoch
    hit_cap: bool               # stopped by max_steps, not by patience
    diverged: bool              # loss became NaN/inf
    seconds: float
    steps_per_epoch: int
    history: dict = field(default_factory=dict)
    model: torch.nn.Module | None = None

    @property
    def best_epoch(self) -> float:
        return self.best_step / self.steps_per_epoch


def train_model(
    data,
    batch_size: int,
    activation: str,
    *,
    lr: float = 0.1,
    eval_every: int = 500,
    patience: int = 10,
    max_steps: int = 60_000,
    epochs: int | None = None,
    seed: int = 0,
    device="cpu",
    train_split: str = "train",
    val_split: str | None = "val",
    track_train_f1: bool = False,
    hidden: int = 128,
    keep_model: bool = False,
) -> TrainResult:
    """Train an MLP with plain mini-batch SGD (fixed learning rate).

    Progress is counted in SGD *updates*, not epochs: one epoch is 476 updates
    for B = 16 but only 8 for B = 1024, so an epoch-based patience would stop
    large batches long before they have converged. The validation macro-F1 is
    measured every ``eval_every`` updates; training stops after ``patience``
    evaluations without improvement (converged) or at ``max_steps`` (cap), and
    the best validation F1 is returned.

    With ``epochs`` set (and ``val_split=None``), it trains exactly that many
    epochs instead (final retraining on train+val: no validation data is left
    for early stopping). ``track_train_f1`` logs the training F1 after every epoch.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    if epochs is None and val_split is None:
        raise ValueError("without validation data the number of epochs must be given")
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    model = MLP(activation, hidden).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)

    x, y = data.tensors(train_split, device)
    xv, yv = data.tensors(val_split, device) if val_split else (None, None)
    steps_per_epoch = math.ceil(len(y) / int(batch_size))
    if epochs is not None:
        max_steps = epochs * steps_per_epoch
    hist = {"eval_step": [], "val_f1": [], "eval_loss": [], "epoch_loss": [], "train_f1": []}
    best, best_step, best_state, since_best = -1.0, 0, None, 0
    diverged = stop = False
    step = 0
    win_loss, win_n = torch.zeros((), device=device), 0
    while not stop:
        ep_loss, ep_n = torch.zeros((), device=device), 0
        for idx in epoch_batches(len(y), int(batch_size), gen, device):
            loss = F.cross_entropy(model(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            l = loss.detach() * len(idx)
            win_loss += l
            ep_loss += l
            win_n += len(idx)
            ep_n += len(idx)
            if val_split and epochs is None and step % eval_every == 0:
                mean_loss = float(win_loss) / win_n
                win_loss, win_n = torch.zeros((), device=device), 0
                if not math.isfinite(mean_loss):
                    diverged = stop = True
                    break
                f1 = macro_f1(yv, predict(model, xv))
                hist["eval_step"].append(step)
                hist["val_f1"].append(f1)
                hist["eval_loss"].append(mean_loss)
                if f1 > best:
                    best, best_step, since_best = f1, step, 0
                    if keep_model:
                        best_state = copy.deepcopy(model.state_dict())
                else:
                    since_best += 1
                    if since_best >= patience:
                        stop = True
                        break
            if step >= max_steps:
                stop = True
                break
        if ep_n == len(y):  # completed epoch
            el = float(ep_loss) / ep_n
            hist["epoch_loss"].append(el)
            if not math.isfinite(el):
                diverged = stop = True
            elif track_train_f1:
                hist["train_f1"].append(macro_f1(y, predict(model, x)))
    hit_cap = (not diverged) and epochs is None and since_best < patience and step >= max_steps
    if keep_model and best_state is not None:
        model.load_state_dict(best_state)
    return TrainResult(
        best_val_f1=0.0 if diverged else max(best, 0.0),
        best_step=best_step,
        steps_run=step,
        epochs_run=step / steps_per_epoch,
        hit_cap=hit_cap,
        diverged=diverged,
        seconds=time.perf_counter() - t0,
        steps_per_epoch=steps_per_epoch,
        history=hist,
        model=model if (keep_model or val_split is None) else None,
    )
