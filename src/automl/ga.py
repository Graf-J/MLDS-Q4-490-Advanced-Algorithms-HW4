"""Genetic Algorithm: roulette rule, one-point crossover, age-based selection.

Implemented from scratch with numpy only (no GA package).

Chromosome ("allele" encoding, default): 11 loci
    locus 0     activation allele in {0: relu, 1: sigmoid, 2: tanh}
    loci 1-10   batch-size code u in [0, 1023] as bits (MSB first),
                B = round(16 * 64 ** (u / 1023))
The log mapping makes every bit string a valid B in [16, 1024], reaches both
ends exactly and spends the resolution where B matters (small batches).
Mutation flips each bit with probability pm and replaces the activation
allele, with probability pm, by one of the two *other* activations.

The "binary" encoding (2 activation bits, invalid code 11 repaired to a random
valid code) is kept only as a negative control: the drift test in the notebook
shows that mutation + repair biases it towards relu (stationary share 2/5,
because 00 is the only valid code without a one-bit path into 11).

One generation (steady state, age based):
    1. lambda = pop_size // lifespan children are bred: two parents are drawn
       with the roulette rule, cut with one-point crossover (prob. pc) and
       mutated;
    2. the children are evaluated;
    3. every member of the old population ages by one generation and the
       lambda oldest are removed, *regardless of fitness*;
    4. the children (age 0) join the survivors.
Fitness therefore only acts through the parent selection; the survivor selection
is purely age based, so every individual lives exactly `lifespan` generations
(the initial ages are staggered, otherwise the whole first population would
die in the same generation).
"""

import math
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np

from .model import ACTIVATIONS

B_BITS = 10
B_MIN, B_MAX = 16, 1024
U_MAX = 2**B_BITS - 1
N_ACT = len(ACTIVATIONS)


# --------------------------------------------------------------------------- batch-size gene
def bits_to_int(bits) -> int:
    v = 0
    for b in bits:
        v = 2 * v + int(b)
    return v


def int_to_bits(v: int, n: int) -> np.ndarray:
    if not 0 <= v < 2**n:
        raise ValueError(f"{v} does not fit into {n} bits")
    return np.array([(v >> (n - 1 - i)) & 1 for i in range(n)], dtype=np.int8)


def u_to_batch(u: int) -> int:
    return int(round(B_MIN * (B_MAX / B_MIN) ** (u / U_MAX)))


def batch_to_u(batch_size: float) -> int:
    """Code u whose decoded batch size is closest to `batch_size` (inverse of u_to_batch)."""
    b = min(max(float(batch_size), B_MIN), B_MAX)
    guess = round(U_MAX * math.log(b / B_MIN) / math.log(B_MAX / B_MIN))
    cands = range(max(0, guess - 2), min(U_MAX, guess + 2) + 1)
    return min(cands, key=lambda u: (abs(u_to_batch(u) - b), u))


# --------------------------------------------------------------------------- encodings
class AlleleEncoding:
    """[activation allele in {0,1,2}] + 10 bits of u (default)."""

    name = "allele"
    n_act_loci = 1
    length = 1 + B_BITS

    def encode(self, batch_size: int, activation: str) -> np.ndarray:
        return np.concatenate([[ACTIVATIONS.index(activation)], int_to_bits(batch_to_u(batch_size), B_BITS)]).astype(np.int8)

    def act_index(self, genome) -> int:
        return int(genome[0])

    def decode(self, genome) -> tuple[int, str]:
        genome = np.asarray(genome)
        if genome.shape != (self.length,):
            raise ValueError(f"genome must have {self.length} loci, got shape {genome.shape}")
        a = self.act_index(genome)
        if not 0 <= a < N_ACT or not np.isin(genome[1:], (0, 1)).all():
            raise ValueError(f"invalid genome {genome.tolist()}")
        return u_to_batch(bits_to_int(genome[1:])), ACTIVATIONS[a]

    def random(self, rng) -> np.ndarray:
        return np.concatenate([[rng.integers(N_ACT)], rng.integers(0, 2, B_BITS)]).astype(np.int8)

    def mutate(self, genome, rng, pm: float) -> np.ndarray:
        g = np.array(genome, dtype=np.int8)
        if rng.random() < pm:  # move to one of the two other activations, uniformly
            g[0] = (g[0] + 1 + rng.integers(N_ACT - 1)) % N_ACT
        flip = rng.random(B_BITS) < pm
        g[1:] = np.where(flip, 1 - g[1:], g[1:])
        return g

    def repair(self, genome, rng) -> np.ndarray:
        return np.array(genome, dtype=np.int8)  # every allele combination is valid


class BinaryEncoding:
    """2 activation bits (00 relu, 01 sigmoid, 10 tanh, 11 invalid -> repaired) + 10 bits of u.

    Negative control only: random repair of 11 is unbiased for a *random*
    genome (1/4 + 1/12 = 1/3 each), but under repeated mutation it drifts to
    relu (stationary share 2/5).
    """

    name = "binary"
    n_act_loci = 2
    length = 2 + B_BITS

    def encode(self, batch_size: int, activation: str) -> np.ndarray:
        return np.concatenate([int_to_bits(ACTIVATIONS.index(activation), 2), int_to_bits(batch_to_u(batch_size), B_BITS)])

    def act_index(self, genome) -> int:
        return bits_to_int(genome[:2])

    def decode(self, genome) -> tuple[int, str]:
        genome = np.asarray(genome)
        if genome.shape != (self.length,):
            raise ValueError(f"genome must have {self.length} loci, got shape {genome.shape}")
        a = self.act_index(genome)
        if a == 3:
            raise ValueError("invalid activation code 11 (genome was not repaired)")
        return u_to_batch(bits_to_int(genome[2:])), ACTIVATIONS[a]

    def random(self, rng) -> np.ndarray:
        return self.repair(rng.integers(0, 2, self.length, dtype=np.int8), rng)

    def mutate(self, genome, rng, pm: float) -> np.ndarray:
        g = np.asarray(genome, dtype=np.int8)
        return np.where(rng.random(len(g)) < pm, 1 - g, g).astype(np.int8)

    def repair(self, genome, rng) -> np.ndarray:
        g = np.array(genome, dtype=np.int8)
        if bits_to_int(g[:2]) == 3:
            g[:2] = int_to_bits(int(rng.integers(N_ACT)), 2)
        return g


ENCODINGS = {"allele": AlleleEncoding(), "binary": BinaryEncoding()}
DEFAULT = ENCODINGS["allele"]
GENOME_LEN = DEFAULT.length


def encode(batch_size: int, activation: str, encoding: str = "allele") -> np.ndarray:
    return ENCODINGS[encoding].encode(batch_size, activation)


def decode(genome, encoding: str = "allele") -> tuple[int, str]:
    return ENCODINGS[encoding].decode(genome)


def random_genome(rng, encoding: str = "allele") -> np.ndarray:
    return ENCODINGS[encoding].random(rng)


def mutate(genome, rng, pm: float, encoding: str = "allele") -> np.ndarray:
    return ENCODINGS[encoding].mutate(genome, rng, pm)


# --------------------------------------------------------------------------- operators
def selection_weights(fitness, scaling: str = "window", window_eps: float = 0.1) -> np.ndarray:
    """Roulette slot widths.

    raw:    w_i = f_i                          (textbook roulette)
    window: w_i = f_i - min f + eps * (max f - min f)
            (windowing: F1 values crowd near 1, so raw roulette would be almost
            uniform; subtracting the population minimum restores selection
            pressure, the eps term keeps the worst individual selectable)
    Non-finite fitness counts as 0. If all widths are 0 every slot gets width 1
    (uniform choice), which also covers a population of identical fitness.
    """
    f = np.nan_to_num(np.asarray(fitness, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    if (f < 0).any():
        raise ValueError("roulette needs non-negative fitness")
    if scaling == "raw":
        w = f.copy()
    elif scaling == "window":
        spread = f.max() - f.min()
        w = f - f.min() + window_eps * spread
    elif scaling == "uniform":  # ablation: no selection pressure at all
        w = np.ones_like(f)
    else:
        raise ValueError(f"unknown scaling {scaling!r}")
    if w.sum() <= 0:
        w = np.ones_like(f)
    return w


def selection_probabilities(fitness, scaling: str = "window", window_eps: float = 0.1) -> np.ndarray:
    w = selection_weights(fitness, scaling, window_eps)
    return w / w.sum()


def roulette_select(fitness, n: int, rng: np.random.Generator, scaling: str = "window", window_eps: float = 0.1) -> np.ndarray:
    """Spin the roulette wheel n times; returns the selected indices.

    Slot i covers [c_{i-1}, c_i) of the cumulative widths c; a pointer r is
    drawn uniformly in [0, c_last). A zero-width slot can never be hit.
    """
    w = selection_weights(fitness, scaling, window_eps)
    cum = np.cumsum(w)
    r = rng.random(n) * cum[-1]
    return np.searchsorted(cum, r, side="right")


def one_point_crossover(p1, p2, rng: np.random.Generator, pc: float = 0.9):
    """Swap the tails after a uniformly drawn cut point k in 1..L-1 (prob. pc).

    Returns (child1, child2, k); k is None when no crossover happened (the
    children are then copies of the parents). k = 0 or L would only copy the
    parents, so these cut points are excluded.
    """
    p1, p2 = np.asarray(p1, dtype=np.int8), np.asarray(p2, dtype=np.int8)
    if rng.random() >= pc:
        return p1.copy(), p2.copy(), None
    k = int(rng.integers(1, len(p1)))
    return np.concatenate([p1[:k], p2[k:]]), np.concatenate([p2[:k], p1[k:]]), k


def age_based_survivors(ages, n_remove: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of the survivors after removing the n_remove oldest.

    Ties in age are broken at random (never by fitness: the selection is age based).
    """
    ages = np.asarray(ages)
    order = np.lexsort((rng.random(len(ages)), -ages))  # oldest first, random tie-break
    return np.sort(order[n_remove:])


# --------------------------------------------------------------------------- the algorithm
@dataclass
class GAConfig:
    pop_size: int = 12
    lifespan: int = 3            # generations an individual stays in the population
    n_generations: int = 15
    pc: float = 0.9              # crossover probability
    pm: float = 1 / GENOME_LEN   # mutation probability per locus
    scaling: str = "window"      # roulette slot widths: window | raw | uniform (ablation)
    window_eps: float = 0.1
    encoding: str = "allele"     # allele (default) | binary (negative control)
    seed: int = 0

    @property
    def n_offspring(self) -> int:
        return max(1, self.pop_size // self.lifespan)


@dataclass
class GAHistory:
    config: dict
    generations: list = field(default_factory=list)  # one population snapshot per generation
    births: list = field(default_factory=list)       # one record per child
    n_fitness_calls: int = 0                          # distinct (B, act) evaluated

    # --- summaries
    def mean_fitness(self) -> np.ndarray:
        return np.array([np.mean(g["fitness"]) for g in self.generations])

    def best_fitness(self) -> np.ndarray:
        return np.array([np.max(g["fitness"]) for g in self.generations])

    def best_of_last_generation(self) -> dict:
        g = self.generations[-1]
        i = int(np.argmax(g["fitness"]))
        return {"B": g["B"][i], "act": g["act"][i], "fitness": g["fitness"][i], "id": g["ids"][i], "age": g["age"][i]}

    def best_ever(self) -> dict:
        best = None
        for g in self.generations:
            i = int(np.argmax(g["fitness"]))
            if best is None or g["fitness"][i] > best["fitness"]:
                best = {"B": g["B"][i], "act": g["act"][i], "fitness": g["fitness"][i], "gen": g["gen"]}
        return best

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "GAHistory":
        return cls(**d)


def _snapshot(gen, genomes, ages, fitness, ids, enc):
    decoded = [enc.decode(g) for g in genomes]
    return {
        "gen": gen,
        "genomes": [g.tolist() for g in genomes],
        "B": [b for b, _ in decoded],
        "act": [a for _, a in decoded],
        "age": [int(a) for a in ages],
        "fitness": [float(f) for f in fitness],
        "ids": [int(i) for i in ids],
    }


def run_ga(fitness_fn: Callable[[int, str], float], cfg: GAConfig = GAConfig(), progress: bool = False) -> GAHistory:
    """Maximise fitness_fn(batch_size, activation) with the GA described above.

    Fitness values are memoised per decoded (B, act), so a configuration that
    reappears (duplicate genome, or different genomes that decode to the same B)
    is not retrained; fitness_fn is assumed deterministic for a given (B, act).
    """
    if cfg.pop_size < 2:
        raise ValueError("pop_size must be >= 2 (crossover needs two parents)")
    rng = np.random.default_rng(cfg.seed)
    enc = ENCODINGS[cfg.encoding]
    hist = GAHistory(config=asdict(cfg))
    memo: dict[tuple[int, str], float] = {}

    def fitness(genome) -> float:
        key = enc.decode(genome)
        if key not in memo:
            f = float(fitness_fn(*key))
            memo[key] = f if math.isfinite(f) else 0.0
        return memo[key]

    genomes = [enc.random(rng) for _ in range(cfg.pop_size)]
    # Staggered initial ages 0..lifespan-1 so the founders do not all die at once.
    ages = np.array([i % cfg.lifespan for i in range(cfg.pop_size)])
    fit = np.array([fitness(g) for g in genomes])
    ids = np.arange(cfg.pop_size)
    next_id = cfg.pop_size
    hist.generations.append(_snapshot(0, genomes, ages, fit, ids, enc))

    for gen in range(1, cfg.n_generations + 1):
        # 1. breed lambda children with roulette parents + one-point crossover + mutation
        children = []
        while len(children) < cfg.n_offspring:
            i, j = roulette_select(fit, 2, rng, cfg.scaling, cfg.window_eps)
            c1, c2, k = one_point_crossover(genomes[i], genomes[j], rng, cfg.pc)
            for c in (c1, c2):
                if len(children) == cfg.n_offspring:
                    break
                child = enc.repair(enc.mutate(c, rng, cfg.pm), rng)
                children.append(child)
                hist.births.append({"gen": gen, "id": next_id, "parents": [int(ids[i]), int(ids[j])], "cut": k})
                next_id += 1
        # 2. evaluate
        child_fit = np.array([fitness(c) for c in children])
        child_ids = np.arange(next_id - len(children), next_id)
        # 3. age-based survivor selection on the old population
        ages = ages + 1
        keep = age_based_survivors(ages, len(children), rng)
        # 4. merge
        genomes = [genomes[k] for k in keep] + children
        ages = np.concatenate([ages[keep], np.zeros(len(children), dtype=int)])
        fit = np.concatenate([fit[keep], child_fit])
        ids = np.concatenate([ids[keep], child_ids])
        hist.generations.append(_snapshot(gen, genomes, ages, fit, ids, enc))
        if progress:
            print(f"gen {gen:2d}  mean {fit.mean():.4f}  best {fit.max():.4f}  evaluations {len(memo)}", flush=True)

    hist.n_fitness_calls = len(memo)
    return hist


def random_search(fitness_fn: Callable[[int, str], float], n_evals: int, seed: int = 0) -> list[float]:
    """Baseline: best-so-far curve of n_evals distinct uniformly random configurations."""
    rng = np.random.default_rng(seed)
    n_distinct = N_ACT * len({u_to_batch(u) for u in range(U_MAX + 1)})
    if n_evals > n_distinct:
        raise ValueError(f"only {n_distinct} distinct configurations exist")
    seen, best, curve = set(), -np.inf, []
    while len(seen) < n_evals:
        key = decode(random_genome(rng))
        if key in seen:
            continue
        seen.add(key)
        best = max(best, fitness_fn(*key))
        curve.append(best)
    return curve
