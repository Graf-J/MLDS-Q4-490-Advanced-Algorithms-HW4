"""Loading, filtering and splitting the EMNIST-digits data.

The files are the per-client Federated EMNIST files of assignment 3
(62 classes: digits, upper- and lowercase letters). The assignment asks for the
digits only, so every sample with a label >= 10 is dropped, the clients are
pooled, and the pooled training data is split 80/20 (stratified by class) into
train and validation. The test set is wrapped in `TestSet`, which counts every
access, so the notebooks can prove it was never touched during tuning.
"""

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
N_CLASSES = 10
N_PIXELS = 28 * 28


def preprocess(images) -> np.ndarray:
    """Per-image transform: flatten to 784 and invert (background 0, stroke 1).

    A fixed, data-independent map: no statistic of the training data is used,
    so nothing from the validation or test data can leak into it.
    """
    return 1.0 - np.asarray(images, dtype=np.float32).reshape(-1, N_PIXELS)


def load_raw(data_dir: Path = DATA_DIR):
    """All 62-class data: ``(x_train, y_train, client_id), (x_test, y_test)``."""
    data_dir = Path(data_dir)
    train = np.load(data_dir / "train_data.npy", allow_pickle=True)
    test = np.load(data_dir / "test_data.npy", allow_pickle=True)
    x = np.concatenate([np.asarray(d["images"], dtype=np.float32) for d in train])
    y = np.concatenate([np.asarray(d["labels"], dtype=np.int64) for d in train])
    cid = np.concatenate([np.full(len(d["labels"]), k) for k, d in enumerate(train)])
    xt = np.asarray(test[0]["images"], dtype=np.float32)
    yt = np.asarray(test[0]["labels"], dtype=np.int64)
    return (x, y, cid), (xt, yt)


def image_hash(image: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(image).tobytes()).hexdigest()


def duplicate_groups(images: np.ndarray) -> np.ndarray:
    """Group id per image; byte-identical images share a group id."""
    ids: dict[str, int] = {}
    return np.array([ids.setdefault(image_hash(im), len(ids)) for im in images])


def stratified_split(y: np.ndarray, groups: np.ndarray, val_frac: float, seed: int):
    """Stratified train/val split that keeps duplicate images on the same side.

    Per class, the duplicate groups are shuffled and assigned to validation until
    round(val_frac * n_class) samples are reached. A group is assigned to the
    class of its first member (duplicates with different labels are dropped
    beforehand in `load_digits`).
    """
    rng = np.random.default_rng(seed)
    val_idx = []
    for c in np.unique(y):
        members = np.flatnonzero(y == c)
        target = int(round(val_frac * len(members)))
        uniq = rng.permutation(np.unique(groups[members]))
        taken = 0
        for g in uniq:
            if taken >= target:
                break
            idx = members[groups[members] == g]
            val_idx.extend(idx)
            taken += len(idx)
    val_idx = np.sort(np.array(val_idx, dtype=np.int64))
    train_idx = np.setdiff1d(np.arange(len(y)), val_idx)
    return train_idx, val_idx


class TestSet:
    """Held-out test data. Every `get()` is counted (must be 0 during tuning)."""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        self._x, self._y = x, y
        self.n_accesses = 0

    def __len__(self) -> int:
        return len(self._y)

    def get(self, device="cpu"):
        self.n_accesses += 1
        return (torch.as_tensor(self._x, device=device), torch.as_tensor(self._y, device=device))


@dataclass
class Data:
    """Digits-only train/val split (numpy) with cached device tensors."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    idx_train: np.ndarray  # positions in the filtered pooled data (for integrity tests)
    idx_val: np.ndarray
    info: dict = field(default_factory=dict)
    _cache: dict = field(default_factory=dict, repr=False)

    def tensors(self, split: str, device="cpu"):
        """(x, y) of 'train', 'val' or 'trainval' as tensors on `device` (cached)."""
        key = (split, str(device))
        if key not in self._cache:
            if split == "trainval":
                x = np.concatenate([self.x_train, self.x_val])
                y = np.concatenate([self.y_train, self.y_val])
            else:
                x, y = getattr(self, f"x_{split}"), getattr(self, f"y_{split}")
            self._cache[key] = (torch.as_tensor(x, device=device), torch.as_tensor(y, device=device))
        return self._cache[key]

    def with_labels(self, y_train: np.ndarray, y_val: np.ndarray) -> "Data":
        """Copy with replaced labels (control experiments, e.g. shuffled labels)."""
        return Data(self.x_train, y_train, self.x_val, y_val, self.idx_train, self.idx_val, dict(self.info))


def load_digits(data_dir: Path = DATA_DIR, val_frac: float = 0.2, split_seed: int = 0, raw=None):
    """Digits-only data: returns ``(Data, TestSet)``.

    Steps: keep labels 0-9; drop byte-identical duplicates whose labels disagree
    (none in practice, but they would make the label noisy); split 80/20
    stratified by class with duplicates kept on the same side; preprocess.
    """
    (x, y, cid), (xt, yt) = raw if raw is not None else load_raw(data_dir)
    n_all, n_test_all = len(y), len(yt)
    keep = y < N_CLASSES
    x, y, cid = x[keep], y[keep], cid[keep]
    groups = duplicate_groups(x)

    # Drop duplicate groups with conflicting labels.
    conflict = np.zeros(len(y), dtype=bool)
    for g in np.unique(groups):
        members = groups == g
        if len(np.unique(y[members])) > 1:
            conflict |= members
    x, y, cid, groups = x[~conflict], y[~conflict], cid[~conflict], groups[~conflict]

    train_idx, val_idx = stratified_split(y, groups, val_frac, split_seed)
    test_keep = yt < N_CLASSES
    xt, yt = xt[test_keep], yt[test_keep]

    train_hashes = {image_hash(im) for im in x}
    info = {
        "n_train_all_classes": n_all,
        "n_test_all_classes": n_test_all,
        "n_digits": len(y),
        "n_test_digits": len(yt),
        "n_duplicate_images": int(len(groups) - len(np.unique(groups))),
        "n_conflicting_duplicates": int(conflict.sum()),
        "n_test_also_in_train": int(sum(image_hash(im) in train_hashes for im in xt)),
        "groups": groups,
        "client_id": cid,
    }
    data = Data(
        preprocess(x[train_idx]), y[train_idx], preprocess(x[val_idx]), y[val_idx],
        train_idx, val_idx, info,
    )
    return data, TestSet(preprocess(xt), yt)
