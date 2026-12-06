"""Many-seed studies of GA, BO and random search on synthetic landscapes.

Every run is summarised by the sequence of *distinct* configurations it
trained (the real cost; repeats are free through the memo / cache) and the
true, noise-free value of each. Runs execute in parallel worker processes and
the summaries are cached in a JSON file keyed by the study specification.
"""

import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import bo, ga, synthetic as sy


def landscape(spec: dict):
    """spec: {'kind': 'peak'|'flat', 'B_opt', 'act', 'width', 'noise', 'noise_seed'} -> (f, truth)."""
    if spec["kind"] == "flat":
        truth = sy.flat()
    else:
        truth = sy.peak(spec["B_opt"], spec["act"], width=spec.get("width", 0.4))
    f = sy.noisy(truth, spec["noise"], seed=spec.get("noise_seed", 0)) if spec.get("noise", 0) > 0 else truth
    return f, truth


def _summarise(evaluated, truth, opt, pick):
    """evaluated: list of (B, act) in call order -> distinct sequence with true values."""
    seen, seq = set(), []
    for k in evaluated:
        if k not in seen:
            seen.add(k)
            seq.append([int(k[0]), k[1], float(truth(*k))])
    out = {"distinct": seq, "pick": [int(pick[0]), pick[1], float(truth(*pick))]}
    if opt is not None:
        out["hits"] = [s[1] == opt[1] and sy.log_distance(s[0], opt[0]) <= 0.25 for s in seq]
    return out


def _run(args):
    method, spec, seed, kw = args
    f, truth = landscape({**spec, "noise_seed": seed})
    opt = (spec["B_opt"], spec["act"]) if spec["kind"] == "peak" else None
    calls = []

    def fn(B, act):
        calls.append((B, act))
        return f(B, act)

    if method == "ga":
        h = ga.run_ga(fn, ga.GAConfig(seed=seed, **kw))
        b = h.best_of_last_generation()
        pick = (b["B"], b["act"])
    elif method == "bo":
        o, h = bo.run_bo(fn, seed=seed, **kw)
        b = h.best()
        pick = (b["B"], b["act"])
        res = _summarise(calls, truth, opt, pick)
        res["log2_B"] = [s["log2_B"] for s in h.steps]
        res["acts"] = [s["act"] for s in h.steps]
        res["n_calls"] = len(h.steps)
        return res
    elif method == "random":
        rng = np.random.default_rng(seed)
        seen = {}
        while len(seen) < kw["n_evals"]:
            k = ga.decode(ga.random_genome(rng))
            if k not in seen:
                seen[k] = fn(*k)
        pick = max(seen, key=seen.get)
    else:
        raise ValueError(method)
    return _summarise(calls, truth, opt, pick)


def study(method: str, spec: dict, seeds, kw: dict | None = None, workers: int = 6, cache: Path | None = None) -> list[dict]:
    """Run `method` on the landscape `spec` for every seed (parallel, cached)."""
    kw = kw or {}
    key = json.dumps([method, spec, list(seeds), kw], sort_keys=True)
    store = {}
    if cache is not None and Path(cache).exists():
        store = json.loads(Path(cache).read_text())
        if key in store:
            return store[key]
    jobs = [(method, spec, s, kw) for s in seeds]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_run, jobs))
    else:
        res = [_run(j) for j in jobs]
    if cache is not None:
        store = json.loads(Path(cache).read_text()) if Path(cache).exists() else {}
        store[key] = res
        Path(cache).write_text(json.dumps(store))
    return res


def best_so_far_curve(run: dict, n: int) -> np.ndarray:
    """Running max of the true value over the distinct configurations evaluated, padded to length n."""
    v = np.maximum.accumulate([s[2] for s in run["distinct"]])
    return np.concatenate([v, np.full(max(0, n - len(v)), v[-1])])[:n]


def first_hit(run: dict) -> float:
    """1-based number of distinct evaluations until the optimum was first evaluated (inf if never)."""
    hits = run.get("hits", [])
    return float(hits.index(True) + 1) if True in hits else math.inf
