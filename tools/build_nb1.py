"""Builds hw-4/1_genetic_algorithm.ipynb (cells only; execute with nbconvert)."""

import sys
from pathlib import Path

import nbformat as nbf

OUT = Path(sys.argv[1])
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


# =====================================================================================
md(r"""
# Part 1: Genetic Algorithm for Hyperparameter Tuning

Tunes the **mini-batch size $B \in [16, 1024]$** and the **hidden-layer activation $\in$ {ReLU, sigmoid, tanh}** of an MLP trained with mini-batch SGD on EMNIST digits. The objective is the **validation macro-F1 at convergence**. The search is a Genetic Algorithm with the **roulette rule**, **one-point crossover** and **age-based selection**, written from scratch (`src/automl/ga.py`, numpy only).

**How to run.** `uv sync`, then *Run All*. Every training run is cached in `checkpoints/evals_<hash>.json`, and the GA history is stored in `checkpoints/ga_main.json`, so a re-run takes about 2 minutes. Delete the files, or set `RETRAIN = True`, to recompute everything (about 1 hour on a GTX 1650). The `<hash>` is a fingerprint of the training code, the protocol and the data split, so stale results can never be reused.

**How to read the tests.** Every test is a markdown cell (**What / Prediction / Pass criterion**), then a code cell that prints `[PASS]`/`[FAIL]` with the measured numbers, then a **Result** cell. The last cell prints the summary of all checks.

| Assignment item | Section |
|---|---|
| Data, split, objective (shared with Part 2) | [§1](#1-data-and-the-objective) |
| GA implementation | [§2](#2-the-genetic-algorithm) |
| Tests of the GA operators (T1 to T4) | [§3](#3-tests-of-the-ga-operators) |
| Tests of the whole GA on landscapes with a known answer (T5 to T7) | [§4](#4-tests-of-the-whole-ga-on-synthetic-landscapes) |
| Tests of the objective: sanity, noise, ground-truth grid (T8 to T10) | [§5](#5-tests-of-the-objective-real-training) |
| **GA run: average/best fitness vs generation, selected hyperparameters**, T11 to T12 | [§6](#6-ga-on-the-real-problem) |
| **Final model: training F1 vs epochs, test F1** | [§7](#7-final-model-and-test-f1) |
| Non-standard plots | [§8](#8-non-standard-plots) |
| Edge cases | [§9](#9-edge-cases) |
| Summary of all checks | [§10](#10-summary-of-all-checks) |
""")

code(r"""
import inspect, json, math, time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from scipy import stats
from sklearn.metrics import f1_score

from automl import ga, synthetic as sy
from automl.checks import check, summary
from automl.data import image_hash, load_digits, load_raw
from automl.landscape import GRID_B, grid_landscape
from automl.model import ACTIVATIONS
from automl.objective import Objective, Protocol
from automl.plotting import ACT_COLORS, COLORS, GRAY, INK_2, save_figure, setup_style
from automl.train import macro_f1, predict, train_model

setup_style()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = Path("checkpoints"); CKPT.mkdir(exist_ok=True)
RETRAIN = False  # True: ignore every cached result

RAW = load_raw()
data, TEST = load_digits(raw=RAW, val_frac=0.2, split_seed=0)
PROTOCOL = Protocol(lr=0.3, eval_every=500, patience=10, max_steps=60_000)
N_SEEDS = 3  # fitness = mean val F1 over 3 training seeds (see T9 and §6.1 for why)
objective = Objective(data, PROTOCOL, device=DEVICE, cache_dir=None if RETRAIN else CKPT, n_seeds=N_SEEDS)
if RETRAIN:  # fresh cache file, same location
    objective.path = CKPT / objective.path.name if objective.path else CKPT / f"evals_{objective.tag}.json"
print(f"device: {DEVICE} | cached training runs: {len(objective.cache)} | cache file: {objective.path}")
""")

# =====================================================================================
md(r"""
## 1. Data and the objective

The data files are the 62-class per-client FEMNIST files of assignment 3, not the `train_X.npy` files named in the PDF. `load_digits` therefore:

1. pools the 100 clients,
2. **keeps the digits only (labels 0 to 9)**, as the assignment asks,
3. inverts the images (background 0, stroke 1; a fixed per-image map, no data statistics),
4. splits **80/20 stratified by class**, keeping byte-identical duplicate images on the same side.

The test set sits behind `TestSet.get()`, which counts every access.
""")

code(r"""
x_all, y_all, _ = RAW[0]
info = data.info
print(f"training files: {info['n_train_all_classes']} samples, {len(np.unique(y_all))} classes"
      f" -> digits only: {info['n_digits']}")
print(f"test file:      {info['n_test_all_classes']} samples -> digits only: {info['n_test_digits']}")
print(f"split: train {len(data.y_train)} | val {len(data.y_val)} | test {len(TEST)}")
print(f"byte-identical duplicates inside the training file: {info['n_duplicate_images']} (conflicting labels: {info['n_conflicting_duplicates']})")
print(f"test images that also occur in the training file:  {info['n_test_also_in_train']}")
print("class counts train:", np.bincount(data.y_train).tolist())
print("class counts val:  ", np.bincount(data.y_val).tolist())
""")

md(r"""
### D: data checks
**What.** The split is the one the assignment asks for, and it cannot leak.
**Pass criterion.** (a) Only labels 0 to 9 everywhere. (b) The validation share is 20 % overall and per class (±1 sample for rounding). (c) No image is in both train and val, duplicates included. (d) The test set has not been accessed.
""")

code(r"""
def test_D():
    yt = TEST._y  # labels only, read without get() (no image access)
    check("D1  only digits 0-9 in train / val / test",
          max(data.y_train.max(), data.y_val.max(), yt.max()) <= 9 and min(data.y_train.min(), data.y_val.min()) >= 0,
          f"label ranges train {data.y_train.min()}-{data.y_train.max()}, val {data.y_val.min()}-{data.y_val.max()}, test {yt.min()}-{yt.max()}")
    n_tr, n_va = np.bincount(data.y_train, minlength=10), np.bincount(data.y_val, minlength=10)
    dev = np.abs(n_va - 0.2 * (n_tr + n_va))
    check("D2  80/20 split, stratified per class",
          abs(len(data.y_val) / (len(data.y_val) + len(data.y_train)) - 0.2) < 1e-3 and dev.max() <= 1.0,
          f"val share {len(data.y_val) / (len(data.y_val) + len(data.y_train)):.4f}, max per-class deviation {dev.max():.1f} samples")
    h_tr = {image_hash(im) for im in data.x_train}
    h_va = {image_hash(im) for im in data.x_val}
    check("D3  no image in both train and val (duplicates kept together)", len(h_tr & h_va) == 0,
          f"{len(h_tr & h_va)} shared images, {info['n_duplicate_images']} duplicates in the file")
    check("D4  test set untouched so far", TEST.n_accesses == 0, f"accesses = {TEST.n_accesses}")

test_D()
""")

md(r"""
<!-- result:d -->
**Result.** The split is clean. Two caveats are documented as edge cases (§9) rather than "fixed":

- The provided test file contains 5 images that are byte-identical to training images. We do not modify the test set; the effect on the test F1 is at most 5/1049 ≈ 0.5 %.
- Train and val share writers (the split is per sample, as asked), so the validation F1 is slightly optimistic compared with the test F1, which may contain unseen writers.

### The objective (shared with Part 2)

$$\text{fitness}(B, a) = \max_t \; \text{macro-F1}_\text{val}\big(\text{MLP}_a \text{ after } t \text{ SGD updates with batch size } B\big)$$

- **Model:** MLP 784 → 128 → activation $a$ → 10. One hidden layer, so "the activation of the hidden layer" is unambiguous.
- **Optimiser:** plain SGD, fixed learning rate 0.3 (not tuned: only $B$ and $a$ vary). It was chosen once in a 27-run pilot (lr ∈ {0.05, 0.1, 0.3} × 3 activations × B ∈ {16, 128, 1024}): it gave the highest F1 for every activation and no divergence. The cross-entropy loss is averaged over the batch.
- **Convergence is measured in updates, not epochs.** Validation runs every 500 SGD updates. Training stops after 10 evaluations without improvement (5,000 updates), or at the cap of 60,000 updates. One epoch is 476 updates for $B=16$ but only 8 for $B=1024$, so an epoch-based patience stops large batches long before they converge. The pilot gave 0.907 for ReLU with $B=1024$ under epoch patience, against 0.958 with update patience.
- **Seed:** the fitness is the **mean over 3 training seeds**, each derived from $(B, a, r)$, which makes the objective deterministic (needed for the GA memo and for reproducibility).
  - T9 measures the seed noise of a single run: SD ≈ 0.0026, the same size as the differences between configurations (T10).
  - The single-seed ablation in §6.1 shows that a GA on one seed selects mostly on noise. Averaging divides the noise SD by √3.
  - Every seed is cached on its own, so the single-seed runs are reused as seed 0.
""")

# =====================================================================================
md(r"""
## 2. The Genetic Algorithm

Pseudo-code is in the README. These are the four operators, taken directly from `src/automl/ga.py`.

**Chromosome (11 loci):** `[activation allele ∈ {0,1,2}] + 10 bits of u`, decoded as $B = \text{round}(16\cdot 64^{u/1023})$.
- The log scale means every bit string is valid and both ends (16 and 1024) are reachable.
- Why an allele gene and not 2 activation bits? Two bits have an invalid code `11` that must be repaired. Test **T6** shows that this binary + repair variant drifts towards ReLU under mutation, so it is implemented only as a negative control (`encoding="binary"`).
""")

code(r"""
for fn in (ga.AlleleEncoding.mutate, ga.selection_weights, ga.roulette_select, ga.one_point_crossover, ga.age_based_survivors):
    print(inspect.getsource(fn))
""")

code(r"""
src = inspect.getsource(ga.run_ga)
print(src[src.index("    genomes = [enc.random"):])
""")

# =====================================================================================
md(r"""
## 3. Tests of the GA operators

### T1: Encoding covers the search space without bias
**What.** We decode every chromosome and draw 30,000 random ones.
**Prediction / pass criterion.**
- (a) Every one of the $3\cdot 2^{10}$ chromosomes decodes to $B\in[16,1024]$ and a valid activation, and both ends are reached.
- (b) encode∘decode is the identity on the decoded configurations, and every integer $B$ is encoded with ≤ 0.5 % relative error.
- (c) The median of $B$ over uniform $u$ is $\sqrt{16\cdot1024}=128$ (log-uniform prior).
- (d) The activations of random chromosomes are uniform (χ², p > 0.01). This also holds for the binary + repair variant, whose bias only appears under mutation (T6).
- (e) Invalid genomes (allele 3, binary code 11) raise an error instead of being silently mapped.
""")

code(r"""
def test_T1():
    rng = np.random.default_rng(0)
    enc = ga.ENCODINGS["allele"]
    allg = [np.concatenate([[a], ga.int_to_bits(u, ga.B_BITS)]) for a in range(3) for u in range(1024)]
    dec = [enc.decode(g) for g in allg]
    Bs = np.array([b for b, _ in dec])
    check("T1a every chromosome valid, B in [16, 1024], ends reached",
          Bs.min() == 16 and Bs.max() == 1024 and {a for _, a in dec} == set(ACTIVATIONS),
          f"{len(allg)} chromosomes, B range {Bs.min()}-{Bs.max()}, {len(set(Bs))} distinct B values")
    rt = all(enc.decode(enc.encode(B, a)) == (B, a) for B, a in set(dec))
    rel = max(abs(enc.decode(enc.encode(B, "relu"))[0] - B) / B for B in range(16, 1025))
    check("T1b encode/decode round trip, max rel. error for any integer B <= 0.5%", rt and rel <= 0.005,
          f"round trip {'ok' if rt else 'BROKEN'}, max rel. error {100 * rel:.2f}%")
    med = np.median([ga.u_to_batch(u) for u in range(1024)])
    check("T1c log-uniform prior: median B = 128", abs(med - 128) <= 1, f"median B = {med}")
    for name in ("allele", "binary"):
        acts = [ga.decode(ga.random_genome(rng, name), name)[1] for _ in range(30000)]
        cnt = np.array([acts.count(a) for a in ACTIVATIONS])
        p = stats.chisquare(cnt).pvalue
        check(f"T1d random '{name}' chromosomes: activations uniform", p > 0.01,
              f"shares {np.round(cnt / cnt.sum(), 3).tolist()}, chi2 p = {p:.2f}")
    bad = 0
    for g, name in ((np.r_[3, np.zeros(10, int)], "allele"), (np.r_[1, 1, np.zeros(10, int)], "binary")):
        try:
            ga.decode(g, name)
        except ValueError:
            bad += 1
    check("T1e invalid genomes raise", bad == 2, f"{bad}/2 raised ValueError")

test_T1()
""")

md(r"""
<!-- result:t1 -->
**Result.** All 3,072 chromosomes are valid. Only 582 distinct $B$ values are representable: at the small end several codes map to the same $B$, and at the large end the step is about 0.4 %. We accept that, because the objective cannot resolve differences that small (T9).
""")

md(r"""
### T2: The roulette rule selects with probability $w_i/\sum_j w_j$
**What.** We spin the wheel $10^5$ times on the fitness vector $f=(0.95, 0.96, 0.97, 0.98, 0.90)$, typical F1 values, with raw and windowed slot widths. We then check degenerate populations and invariances.
**Prediction / pass criterion.**
- (a) The empirical frequencies match the theoretical probabilities (χ² p > 0.01), and these probabilities are computed by hand: raw $f_i/\sum f$; window $(f_i-f_\min+0.1\,\Delta)/\sum$.
- (b) Selection pressure (p_best/p_worst): raw roulette is almost uniform (< 1.2) and windowing restores it (> 5). This is the reason we use windowing.
- (c) All fitness equal → uniform; all zero → uniform; NaN counts as 0; a slot of width zero is never hit.
- (d) Raw is scale-invariant ($f$ and $2f$ give the same probabilities) and windowing is shift-invariant ($f$ and $f+c$).
""")

code(r"""
def test_T2():
    rng = np.random.default_rng(1)
    f = np.array([0.95, 0.96, 0.97, 0.98, 0.90])
    hand = {"raw": f / f.sum()}
    w = f - f.min() + 0.1 * (f.max() - f.min()); hand["window"] = w / w.sum()
    pressure = {}
    for sc in ("raw", "window"):
        p = ga.selection_probabilities(f, sc)
        cnt = np.bincount(ga.roulette_select(f, 100_000, rng, sc), minlength=5)
        pv = stats.chisquare(cnt, p * cnt.sum()).pvalue
        pressure[sc] = p.max() / p.min()
        check(f"T2a {sc:6s} roulette frequencies = w_i / sum w", np.allclose(p, hand[sc]) and pv > 0.01,
              f"theory {np.round(p, 3).tolist()}, measured {np.round(cnt / cnt.sum(), 3).tolist()}, chi2 p = {pv:.2f}")
    check("T2b selection pressure p_best/p_worst: raw < 1.2, window > 5",
          pressure["raw"] < 1.2 and pressure["window"] > 5,
          f"raw {pressure['raw']:.2f}, window {pressure['window']:.1f}")
    n = 40_000
    cases = {
        "all equal": (np.full(4, 0.97), "window", np.full(4, 0.25)),
        "all zero": (np.zeros(4), "raw", np.full(4, 0.25)),
        "NaN -> 0": (np.array([np.nan, 0.5, 0.5, 0.0]), "raw", np.array([0, 0.5, 0.5, 0])),
        "zero-width slots": (np.array([0.0, 0.0, 0.9, 0.0]), "raw", np.array([0, 0, 1.0, 0])),
    }
    ok, det = True, []
    for name, (ff, sc, expect) in cases.items():
        freq = np.bincount(ga.roulette_select(ff, n, rng, sc), minlength=4) / n
        good = np.abs(freq - expect).max() < 0.01 and np.all(freq[expect == 0] == 0)
        ok &= good
        det.append(f"{name}: {np.round(freq, 3).tolist()}")
    check("T2c degenerate populations", ok, "; ".join(det))
    inv = (np.allclose(ga.selection_probabilities(f, "raw"), ga.selection_probabilities(2 * f, "raw"))
           and np.allclose(ga.selection_probabilities(f, "window"), ga.selection_probabilities(f + 0.5, "window")))
    check("T2d raw scale-invariant, window shift-invariant", inv)

test_T2()
""")

md(r"""
<!-- result:t2 -->
**Result.** The wheel implements $w_i/\sum w$ exactly. The important number is the selection pressure. With F1 values between 0.90 and 0.98, **raw roulette prefers the best individual over the worst by only a factor of about 1.09**, which is practically random selection. Windowing turns that into a factor of about 11, while the worst individual stays selectable. T5 shows the effect on the whole GA.
""")

md(r"""
### T3: One-point crossover and mutation
**What.** 20,000 crossovers of random parents with $p_c=1$, 20,000 with $p_c=0.9$, and $10^5$ mutations.
**Prediction / pass criterion.**
- (a) The children are exactly prefix(parent 1)+suffix(parent 2) and vice versa. Consequently every locus is conserved: child1 + child2 = parent1 + parent2.
- (b) The cut point is uniform over 1 to 10 (χ² p > 0.01). It is never 0 or 11, which would only copy the parents.
- (c) The share without crossover is $1-p_c=0.1$ (±3 SE).
- (d) Identical parents give identical children (crossover alone creates nothing new).
- (e) Mutation: each bit flips with rate $p_m$, and the activation changes with rate $p_m$, uniformly to one of the two other activations and never to itself.
""")

code(r"""
def test_T3():
    rng = np.random.default_rng(2)
    enc = ga.ENCODINGS["allele"]
    L = enc.length
    cuts, struct_ok = [], True
    for _ in range(20_000):
        a, b = enc.random(rng), enc.random(rng)
        c1, c2, k = ga.one_point_crossover(a, b, rng, 1.0)
        cuts.append(k)
        struct_ok &= (np.array_equal(c1, np.r_[a[:k], b[k:]]) and np.array_equal(c2, np.r_[b[:k], a[k:]])
                      and np.array_equal(c1 + c2, a + b))
    check("T3a children = prefix/suffix of the parents, loci conserved", struct_ok)
    cnt = np.bincount(cuts, minlength=L + 1)
    pv = stats.chisquare(cnt[1:L]).pvalue
    check("T3b cut point uniform on 1..L-1, never 0 or L", cnt[0] == 0 and cnt[L] == 0 and pv > 0.01,
          f"counts {cnt[1:L].tolist()}, chi2 p = {pv:.2f}")
    nx = sum(ga.one_point_crossover(enc.random(rng), enc.random(rng), rng, 0.9)[2] is None for _ in range(20_000))
    se = math.sqrt(0.1 * 0.9 / 20_000)
    check("T3c share without crossover = 1 - pc = 0.1", abs(nx / 20_000 - 0.1) < 3 * se, f"{nx / 20_000:.4f} (3 SE = {3 * se:.4f})")
    a = enc.random(rng)
    same = all(np.array_equal(c, a) for c in ga.one_point_crossover(a, a, rng, 1.0)[:2])
    check("T3d identical parents -> identical children", same)
    pm, n = 0.1, 100_000
    g0 = enc.random(rng)
    muts = np.array([enc.mutate(g0, rng, pm) for _ in range(n)])
    bit_rate = (muts[:, 1:] != g0[1:]).mean()
    changed = muts[:, 0] != g0[0]
    to = np.bincount(muts[changed, 0], minlength=3)
    others = [i for i in range(3) if i != g0[0]]
    check("T3e mutation: bit rate = pm, activation rate = pm, uniform to the 2 others",
          abs(bit_rate - pm) < 0.002 and abs(changed.mean() - pm) < 0.003 and to[g0[0]] == 0
          and abs(to[others[0]] / changed.sum() - 0.5) < 0.02,
          f"bit flip rate {bit_rate:.4f}, activation change rate {changed.mean():.4f}, split {to[others].tolist()}")

test_T3()
""")

md(r"""
<!-- result:t3 -->
**Result.** The cut at $k=1$ separates the activation gene from the batch-size bits. So the operator can recombine "the activation of one parent" with "the batch size of the other", which is the most meaningful recombination for this problem. Cuts inside the 10 bits recombine the coarse and fine parts of $B$.
""")

md(r"""
### T4: Age-based survivor selection
**What.** We run the GA for 30 generations on a synthetic landscape and follow every individual from birth to death.
**Prediction / pass criterion.**
- (a) The population size stays $N=12$.
- (b) After selection nobody is older than $L-1=2$, and every individual born during the run lives exactly $L=3$ generations.
- (c) The founders live 1, 2 or 3 generations (4 each), because their starting ages are staggered. Without staggering, all 12 would die together in generation 3.
- (d) The removed individuals are always the oldest. With equal ages, the tie-break is uniform (χ² p > 0.01).
- (e) The selection is **not elitist**: the best individual is removed in some generations, so the "best of population" curve can go down.
""")

code(r"""
def lifetimes(h):
    life = {}
    for g in h.generations[1:]:  # generations survived after birth
        for i in g["ids"]:
            life[i] = life.get(i, 0) + 1
    return life

def test_T4():
    cfg = ga.GAConfig(seed=3, n_generations=30)
    h = ga.run_ga(sy.peak(96, "tanh", width=0.4), cfg)
    sizes = {len(g["ids"]) for g in h.generations}
    check("T4a population size constant", sizes == {cfg.pop_size}, f"sizes {sizes}")
    life = lifetimes(h)
    last_born = max(life) - cfg.n_offspring * cfg.lifespan
    born = [life[i] for i in life if cfg.pop_size <= i <= last_born]  # children appear in their birth snapshot
    maxage = max(max(g["age"]) for g in h.generations)
    check("T4b max age L-1 = 2, every child lives exactly L = 3 generations", maxage == 2 and set(born) == {3},
          f"max age {maxage}, lifetimes of {len(born)} children: {sorted(set(born))}")
    founders = sorted(life.get(i, 0) + 1 for i in range(cfg.pop_size))  # +1: generation 0
    check("T4c staggered founders live 1, 2, 3 generations (4 each)", founders == [1] * 4 + [2] * 4 + [3] * 4, f"{founders}")
    rng = np.random.default_rng(4)
    ok = all(set(np.setdiff1d(np.arange(12), ga.age_based_survivors(a, 4, rng))) ==
             set(np.argsort(-a, kind="stable")[:4]) for a in [rng.permutation(12) for _ in range(500)])
    removed = np.bincount(np.concatenate([np.setdiff1d(np.arange(12), ga.age_based_survivors(np.zeros(12), 4, rng))
                                          for _ in range(6000)]), minlength=12)
    pv = stats.chisquare(removed).pvalue
    check("T4d the oldest are removed; ties broken uniformly", ok and pv > 0.01, f"tie-break chi2 p = {pv:.2f}")
    died = sum(g0["ids"][int(np.argmax(g0["fitness"]))] not in g1["ids"] for g0, g1 in zip(h.generations, h.generations[1:]))
    drops = int((np.diff(h.best_fitness()) < 0).sum())
    check("T4e not elitist: the best individual dies in some generations", died > 0,
          f"best removed in {died}/{cfg.n_generations} generations, best-of-population curve drops {drops} times")

test_T4()
""")

md(r"""
<!-- result:t4 -->
**Result.** Every individual lives exactly $L$ generations whatever its fitness, so fitness acts **only through the roulette**. In return, the best configuration found so far can die. We therefore log both the "best of the current population", which is what the assignment asks for (the best vector of the last generation), and the "best ever".
""")

# =====================================================================================
md(r"""
## 4. Tests of the whole GA on synthetic landscapes

Real fitness evaluations take 20 to 60 s. Synthetic landscapes with the same interface `f(B, act)` cost microseconds, so we can run the GA hundreds of times on problems **whose answer we know**. They return values in the same narrow band as real F1 scores (0.90 to 0.98):
$$f(B,a) = 0.90 + 0.08 \cdot \ell(a)\cdot \exp\!\big(-(\log_2 B - \log_2 B^*)^2 / (2w^2)\big),\qquad \ell(a^*) = 1,\ \ell(\cdot) \in \{0.85, 0.6\}.$$

### T5: The GA finds a known optimum, and the roulette is what drives it
**What.** 100 GA runs (same budget as the real run: $N=12$, 15 generations, about 50 distinct evaluations) on a narrow peak $B^*=96$, $a^*=$tanh, $w=0.4$ octaves. We compare windowed roulette, raw roulette, **uniform selection** (ablation: no fitness information at all) and **random search** with the same number of evaluations. Then we move the optimum to the edges of the search space ($B^*=16$ and $1024$) and to another activation.
**Prediction / pass criterion.**
- (a) With windowed roulette, the share of evaluations near the optimum (right activation, within ±0.5 octaves) is ≥ 2.5 × the prior share (5.6 %). With uniform selection it stays at the prior (±2 pp).
- (b) Windowed roulette hits the optimum (best ever within ±0.25 octaves, right activation) more often than uniform selection.
- (c) The mean fitness of the population rises with windowed roulette (gen 15 > gen 0 by > 0.01) and not with uniform selection (< 0.005).
- (d) Moving the optimum to $B^*=16$/tanh, $B^*=1024$/tanh or $B^*=96$/sigmoid: the hit rate stays ≥ 60 % for each (the boundaries are reachable).
""")

code(r"""
def ga_stats(f, opt, scaling="window", n=100, **kw):
    hits, near, mean0, mean_end, evals = [], [], [], [], []
    for s in range(n):
        h = ga.run_ga(f, ga.GAConfig(seed=s, scaling=scaling, **kw))
        be = h.best_ever()
        hits.append(be["act"] == opt[1] and sy.log_distance(be["B"], opt[0]) <= 0.25)
        pts = [(g["B"][i], g["act"][i]) for g in h.generations for i in range(len(g["ids"])) if g["age"][i] == 0 or g["gen"] == 0]
        near.append(np.mean([a == opt[1] and sy.log_distance(B, opt[0]) <= 0.5 for B, a in pts]))
        m = h.mean_fitness(); mean0.append(m[0]); mean_end.append(m[-1]); evals.append(h.n_fitness_calls)
    return dict(hit=np.mean(hits), near=np.mean(near), rise=np.mean(mean_end) - np.mean(mean0), evals=np.mean(evals))

def random_hits(f, opt, n_evals, n=100):
    hits = []
    for s in range(n):
        rng, seen = np.random.default_rng(10_000 + s), {}
        while len(seen) < n_evals:
            k = ga.decode(ga.random_genome(rng)); seen[k] = f(*k)
        b = max(seen, key=seen.get)
        hits.append(b[1] == opt[1] and sy.log_distance(b[0], opt[0]) <= 0.25)
    return np.mean(hits)

def prior_near(opt, n=50_000):
    rng = np.random.default_rng(5)
    return np.mean([(lambda d: d[1] == opt[1] and sy.log_distance(d[0], opt[0]) <= 0.5)(ga.decode(ga.random_genome(rng))) for _ in range(n)])

T5 = {}
def test_T5():
    opt = (96, "tanh"); f = sy.peak(*opt, width=0.4)
    res = {sc: ga_stats(f, opt, sc) for sc in ("window", "raw", "uniform")}
    prior = prior_near(opt)
    res["random search"] = {"hit": random_hits(f, opt, int(round(res["window"]["evals"])))}
    T5.update(res=res, prior=prior)
    for k, r in res.items():
        print(f"{k:14s} hit rate {r['hit']:.2f}" + (f" | evaluations near optimum {r['near']:.3f} | mean-fitness rise {r['rise']:+.4f} | distinct evaluations {r['evals']:.1f}" if "near" in r else ""))
    print(f"prior share near optimum: {prior:.3f}")
    check("T5a window concentrates evaluations near the optimum (>= 2.5x prior); uniform stays at prior",
          res["window"]["near"] >= 2.5 * prior and abs(res["uniform"]["near"] - prior) < 0.02,
          f"window {res['window']['near']:.3f} ({res['window']['near'] / prior:.1f}x), uniform {res['uniform']['near']:.3f}, prior {prior:.3f}")
    check("T5b window hits the optimum more often than uniform selection",
          res["window"]["hit"] > res["uniform"]["hit"],
          f"window {res['window']['hit']:.2f}, raw {res['raw']['hit']:.2f}, uniform {res['uniform']['hit']:.2f}, random search {res['random search']['hit']:.2f}")
    check("T5c mean fitness rises with window (> 0.01), not with uniform (< 0.005)",
          res["window"]["rise"] > 0.01 and res["uniform"]["rise"] < 0.005,
          f"window {res['window']['rise']:+.4f}, raw {res['raw']['rise']:+.4f}, uniform {res['uniform']['rise']:+.4f}")
    moved = {o: ga_stats(sy.peak(*o, width=0.4), o)["hit"] for o in [(16, "tanh"), (1024, "tanh"), (96, "sigmoid")]}
    check("T5d optimum moved to the edges / another activation: hit rate >= 0.6 each", min(moved.values()) >= 0.6,
          ", ".join(f"B*={o[0]} {o[1]}: {v:.2f}" for o, v in moved.items()))

test_T5()
""")

md(r"""
<!-- result:t5 -->
**Result.**
- The roulette works as the engine of the GA. With windowing, the GA spends a multiple of the prior share of its evaluations near the optimum, and the population mean climbs. With uniform selection (all else identical) it does neither.
- **Raw roulette behaves almost like uniform selection**, as T2 predicted from the selection pressure of about 1.09.
- **Caveat:** with only about 50 evaluations in a 2-D space, plain random search is a strong baseline for the "best ever" hit rate, close to the GA. The GA's advantage is that it *exploits* the good region; it does not guarantee a better single best. This matters for the comparison with BO in Part 2.
""")

md(r"""
### T6: Neutrality: no hidden bias in the operators (drift test)
**What.** On a **flat** landscape, selection carries no information, so the population performs a random walk (genetic drift). In expectation it must stay at the prior: activations 1/3 each, $u$ uniform. We run 1,000 GAs for 30 generations and take **one random individual per run** (individuals within a run are correlated). We do this for the allele encoding and for the binary + repair control.
**Prediction / pass criterion.**
- (a) Allele encoding: activations uniform (χ² p > 0.01) and $u$ uniform on [0, 1023] (KS p > 0.01).
- (b) Binary + repair: **biased towards ReLU**, with a predicted stationary share of exactly 2/5. ReLU (`00`) is the only valid code without a one-bit path into `11`. Balancing the flows gives $2q\,\pi_r = \tfrac43 q(1-\pi_r)$, so $\pi_r = 2/5$. Measured within ±0.05.
""")

code(r"""
def drift(encoding, n=1000, gens=30):
    acts, us = [], []
    for s in range(n):
        h = ga.run_ga(sy.flat(), ga.GAConfig(seed=s, encoding=encoding, n_generations=gens,
                                             pm=1 / ga.ENCODINGS[encoding].length))
        g = h.generations[-1]; i = np.random.default_rng(s).integers(len(g["ids"]))
        gen = np.array(g["genomes"][i])
        acts.append(g["act"][i]); us.append(ga.bits_to_int(gen[ga.ENCODINGS[encoding].n_act_loci:]))
    return np.array([acts.count(a) for a in ACTIVATIONS]), np.array(us)

T6 = {}
def test_T6():
    cnt, us = drift("allele")
    p_act = stats.chisquare(cnt).pvalue
    p_u = stats.kstest((us + 0.5) / 1024, "uniform").pvalue
    check("T6a allele encoding is neutral under drift (activations and u stay uniform)", p_act > 0.01 and p_u > 0.01,
          f"activation shares {np.round(cnt / cnt.sum(), 3).tolist()} (chi2 p = {p_act:.2f}), u KS p = {p_u:.2f}")
    cnt_b, _ = drift("binary")
    share = cnt_b[0] / cnt_b.sum()
    T6.update(allele=cnt, binary=cnt_b)
    check("T6b binary+repair drifts to relu with share 2/5 (detects the bias)", abs(share - 0.4) < 0.05,
          f"shares {np.round(cnt_b / cnt_b.sum(), 3).tolist()}, relu {share:.3f} vs predicted 0.400")

test_T6()
""")

md(r"""
<!-- result:t6 -->
**Result.** This test is the reason for the allele gene.
- Repairing the invalid code `11` with a random valid code **is** unbiased for a single random chromosome (T1d passes for both encodings).
- Under repeated mutation, however, the binary variant drifts to ReLU at the share predicted by the Markov chain. On the real problem this would have looked like "the GA prefers ReLU" without any evidence from the data.
- The allele gene with symmetric mutation removes the bias. That is why it is the default.
""")

md(r"""
### T7: Ablations: diversity and premature convergence
**What.** The mean bit entropy of the final population (1 = maximally diverse, 0 = all bits fixed), on the peak landscape, 30 generations, 50 seeds. Three variants: $p_m=0$ (crossover only), $p_m=1/11$ (default), and $p_c=0$ (mutation only).
**Prediction / pass criterion.**
- (a) $p_m=0$: crossover can only recombine existing alleles, so the population converges prematurely: entropy < 0.05.
- (b) The default keeps diversity: entropy > 0.3.
- (c) $p_c=0$ still finds the optimum (mutation alone is a valid local search), but less often than with crossover (hit rate lower or equal).
""")

code(r"""
def bit_entropy(h):
    G = np.array(h.generations[-1]["genomes"])[:, 1:]
    p = np.clip(G.mean(0), 1e-12, 1 - 1e-12)
    return float(np.mean(-(p * np.log2(p) + (1 - p) * np.log2(1 - p))))

def test_T7():
    f = sy.peak(96, "tanh", width=0.4)
    ent = {name: np.mean([bit_entropy(ga.run_ga(f, ga.GAConfig(seed=s, n_generations=30, **kw))) for s in range(50)])
           for name, kw in {"pm=0": dict(pm=0.0), "default": {}, "pc=0": dict(pc=0.0)}.items()}
    check("T7a/b pm = 0 -> premature convergence (entropy < 0.05); default keeps diversity (> 0.3)",
          ent["pm=0"] < 0.05 and ent["default"] > 0.3, ", ".join(f"{k}: {v:.3f}" for k, v in ent.items()))
    h_pc0 = ga_stats(f, (96, "tanh"), pc=0.0)["hit"]
    h_def = T5["res"]["window"]["hit"]
    check("T7c mutation only (pc = 0) works but not better than with crossover", 0 < h_pc0 <= h_def + 0.05,
          f"hit rate pc=0: {h_pc0:.2f}, default: {h_def:.2f}")

test_T7()
""")

md(r"""
<!-- result:t7 -->
**Result.** Mutation is what keeps the population exploring. Without it, the small population ($N=12$) fixes all its bits within a few generations, wherever they happen to be.
""")

# =====================================================================================
md(r"""
## 5. Tests of the objective (real training)

The GA can only be as good as the fitness it receives. These tests check that the objective measures what it should, and how much it is affected by noise.

### T8: Objective sanity
**What and pass criterion.**
- (a) Our macro-F1 equals scikit-learn's `f1_score(average="macro")` (test oracle only) to $10^{-12}$. We check real predictions, random predictions, and a case where one class is never predicted.
- (b) **Shuffled training labels** destroy the signal, so the val F1 must fall to chance level (≤ 0.15; chance ≈ 0.10). This shows that the pipeline really learns from the labels and nothing leaks.
- (c) **Divergence / collapse:**
  - A NaN in the input (one corrupted pixel) makes the loss NaN. The run must stop, be flagged, and return fitness 0 without crashing.
  - A far too large learning rate (lr = 50) does *not* produce NaN in this network: the ReLU units die and the run collapses to a chance-level F1. That case must be scored low (≤ 0.15) by the normal path.
- (d) Configurations outside the search space ($B$=15, 1025, 64.0, "gelu") are rejected instead of silently clipped.
- (e) Determinism: the same $(B, a, \text{seed})$ trained twice gives the identical F1.
""")

code(r"""
def test_T8():
    rng = np.random.default_rng(6)
    r = train_model(data, 128, "relu", lr=0.1, max_steps=3000, seed=0, device=DEVICE, keep_model=True)
    xv, yv = data.tensors("val", DEVICE)
    pred = predict(r.model, xv).cpu().numpy()
    cases = [(data.y_val, pred), (data.y_val, rng.integers(0, 10, len(data.y_val))),
             (data.y_val, np.where(pred == 3, 5, pred))]
    err = max(abs(macro_f1(a, b) - f1_score(a, b, average="macro")) for a, b in cases)
    check("T8a own macro-F1 == sklearn (incl. a class never predicted)", err < 1e-12, f"max |diff| = {err:.1e}")
    shuffled = data.with_labels(rng.permutation(data.y_train), data.y_val)
    rs = train_model(shuffled, 128, "relu", lr=0.1, max_steps=10_000, seed=0, device=DEVICE)
    check("T8b shuffled training labels -> chance-level val F1 (<= 0.15)", rs.best_val_f1 <= 0.15,
          f"val F1 {rs.best_val_f1:.3f} (with true labels after 3000 updates: {r.best_val_f1:.3f})")
    bad_x = data.x_train.copy(); bad_x[0, 0] = np.nan
    corrupt = type(data)(bad_x, data.y_train, data.x_val, data.y_val, data.idx_train, data.idx_val, dict(data.info))
    rn = train_model(corrupt, 16, "relu", lr=0.3, max_steps=5000, seed=0, device=DEVICE)
    rd = train_model(data, 16, "relu", lr=50.0, max_steps=5000, seed=0, device=DEVICE)
    check("T8c NaN loss is flagged (fitness 0); lr = 50 collapses to chance (<= 0.15)",
          rn.diverged and rn.best_val_f1 == 0.0 and not rd.diverged and rd.best_val_f1 <= 0.15,
          f"NaN input: diverged={rn.diverged} after {rn.steps_run} updates, fitness {rn.best_val_f1} | "
          f"lr=50: diverged={rd.diverged}, fitness {rd.best_val_f1:.3f}")
    rejected = 0
    for B, a in [(15, "relu"), (1025, "relu"), (64.0, "relu"), (64, "gelu")]:
        try:
            objective(B, a)
        except (ValueError, TypeError):
            rejected += 1
    check("T8d out-of-range configurations rejected", rejected == 4, f"{rejected}/4 rejected")
    r1 = train_model(data, 256, "tanh", lr=0.1, max_steps=2000, seed=7, device=DEVICE)
    r2 = train_model(data, 256, "tanh", lr=0.1, max_steps=2000, seed=7, device=DEVICE)
    check("T8e same seed -> identical result", r1.best_val_f1 == r2.best_val_f1 and r1.history == r2.history,
          f"F1 {r1.best_val_f1:.5f} vs {r2.best_val_f1:.5f}")

test_T8()
""")

md(r"""
<!-- result:t8 -->
**Result.** The objective learns from the labels (shuffling them drops it to chance), cannot crash the search when training diverges, and only accepts points from the search space. Training can fail in two different ways, and both are handled: a NaN loss is flagged and scored 0, and a collapse with a finite loss (dead ReLUs at lr = 50) is scored at chance level by the normal path. Mapping continuous suggestions into the space is the job of the search algorithm. This matters for BO in Part 2, which proposes real-valued $B$.
""")

md(r"""
### T9: How noisy is the fitness?
**What.** We train 3 configurations with 5 different seeds each, 15 runs in total.
**Why.** The seed SD decides how many seeds the fitness must average before the differences between configurations are larger than the noise (checked in T10b and T10e).
""")

code(r"""
NOISE_CFG = [(64, "relu"), (64, "tanh"), (64, "sigmoid")]
noise = {c: np.array([objective.evaluate(*c, rep=r)["val_f1"] for r in range(5)]) for c in NOISE_CFG}
for c, v in noise.items():
    print(f"{c[1]:7s} B={c[0]:3d}: mean {v.mean():.4f}  sd {v.std(ddof=1):.4f}  range {v.min():.4f}-{v.max():.4f}")
SEED_SD = float(np.sqrt(np.mean([v.var(ddof=1) for v in noise.values()])))
SD_MEAN = SEED_SD / math.sqrt(N_SEEDS)
print(f"pooled seed SD of one run: {SEED_SD:.4f} -> SD of the {N_SEEDS}-seed fitness: {SD_MEAN:.4f}")
""")

md(r"""
### T10: Ground-truth grid and the expected effects of the hyperparameters
**What.** Brute force over 3 activations × 7 batch sizes ($2^4 \dots 2^{10}$), 3 seeds each (the same fitness as the GA uses): 63 runs. This is the reference "landscape" that the GA (T11) and BO (Part 2) are checked against.
**Prediction / pass criterion.**
- (a) Sigmoid needs the most updates to converge: it saturates, and its derivative is at most 1/4, compared with 1 for ReLU and tanh.
- (b) The activation is identifiable. The best activation beats each other activation in a **paired comparison over the 7 batch sizes**: it wins at ≥ 6 of 7 batch sizes, and the mean paired difference is > 3 standard errors, with SE $= \text{SD}_{3\text{-seed}}\sqrt{2/7}$.
  - The comparison is paired because the noise of a 7-cell average is $\sqrt{7}$ times smaller than that of a single cell; the batch-size effect, shared by both activations, cancels in the differences.
- (c) The convergence criterion fires: fewer than 20 % of the runs hit the update cap.
- (d) Large batches need *more epochs* but not more *updates*. The ratio epochs(B=1024)/epochs(B=16) is ≫ 10.
""")

code(r"""
grid = grid_landscape(objective, n_reps=N_SEEDS, progress=False)
M = grid["mean"]
recs = grid["records"]
print("val F1 (rows: activation, cols: B)")
print("         " + " ".join(f"{B:>7d}" for B in GRID_B))
for a, act in enumerate(ACTIVATIONS):
    print(f"{act:8s} " + " ".join(f"{M[a, b]:7.4f}" for b in range(len(GRID_B))))
steps = {act: np.mean([recs[(act, B, r)]["best_step"] for B in GRID_B for r in range(N_SEEDS)]) for act in ACTIVATIONS}
caps = np.mean([r["hit_cap"] for r in recs.values()])

def test_T10():
    act_mean = M.mean(1)
    check("T10a sigmoid needs the most updates to converge (mean best_step)",
          max(steps, key=steps.get) == "sigmoid",
          "mean F1 " + ", ".join(f"{a} {m:.4f}" for a, m in zip(ACTIVATIONS, act_mean))
          + " | updates to best " + ", ".join(f"{a} {s:.0f}" for a, s in steps.items()))
    best = int(np.argmax(act_mean)); se = SD_MEAN * math.sqrt(2 / len(GRID_B))
    det, ok = [], True
    for o in range(3):
        if o == best:
            continue
        d = M[best] - M[o]
        wins, z = int((d > 0).sum()), d.mean() / se
        ok &= wins >= 6 and z > 3
        det.append(f"{ACTIVATIONS[best]} vs {ACTIVATIONS[o]}: wins {wins}/7, mean diff {d.mean():.4f} = {z:.1f} SE")
    check("T10b best activation wins the paired comparison over B (>= 6/7, > 3 SE)", ok, "; ".join(det))
    check("T10c convergence criterion fires (< 20% of runs hit the cap)", caps < 0.2, f"{100 * caps:.0f}% hit the cap")
    e16 = np.mean([recs[(a, 16, r)]["best_epoch"] for a in ACTIVATIONS for r in range(N_SEEDS)])
    e1024 = np.mean([recs[(a, 1024, r)]["best_epoch"] for a in ACTIVATIONS for r in range(N_SEEDS)])
    check("T10d large B needs many more epochs (ratio >> 10)", e1024 / e16 > 10,
          f"epochs to best: B=16 {e16:.0f}, B=1024 {e1024:.0f} (x{e1024 / e16:.0f})")

test_T10()
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for a, act in enumerate(ACTIVATIONS):
    axes[0].plot(GRID_B, M[a], "o-", color=ACT_COLORS[act], label=act)
    axes[0].fill_between(GRID_B, M[a] - SD_MEAN, M[a] + SD_MEAN, color=ACT_COLORS[act], alpha=0.15, lw=0)
axes[0].set(xscale="log", xlabel="batch size B", ylabel="val macro-F1 (mean of 3 seeds)", title="Grid landscape (band: ±1 SD of the fitness)")
axes[0].set_xticks(GRID_B, [str(b) for b in GRID_B]); axes[0].legend()
for act, B, ls in [("relu", 16, "-"), ("relu", 1024, "--"), ("sigmoid", 16, "-"), ("sigmoid", 1024, "--")]:
    r = recs[(act, B, 0)]
    xs = PROTOCOL.eval_every * np.arange(1, len(r["val_curve"]) + 1)
    axes[1].plot(xs, r["val_curve"], ls, color=ACT_COLORS[act], label=f"{act}, B={B}")
axes[1].set(xlabel="SGD updates", ylabel="val macro-F1", title="Convergence measured in updates", ylim=(0.88, 0.975))
axes[1].legend()
fig.tight_layout(); save_figure(fig, "p1_grid"); plt.show()
""")

md(r"""
<!-- result:t10 -->
**Result.** See the printed grid and the figure (3-seed means).
- **ReLU is best at every batch size.** For ReLU, small batches (16 to 32) are best, about 0.006 (≈ 4 SD) above $B \ge 256$. This is consistent with the regularising effect of noisier small-batch SGD at a fixed learning rate.
- Sigmoid and tanh are flat in $B$ to within about 2 SD.
- At convergence, the batch size mainly changes *how long* training takes (T10d), and only slightly *where* it ends. The whole landscape spans just 0.012 F1, so the exact $B$ chosen by any search is only meaningful up to the noise level.
""")

md(r"""
### T10e: How much does the noise hurt the GA? (simulation on a replica of the real landscape)
**What.** A "digital twin" of the real problem: the measured grid means, interpolated linearly in $\log_2 B$ per activation, plus Gaussian noise. The noise is fixed per configuration, like our seeded objective, with SD $\sigma$ = one seed (0.0026), $\sigma/\sqrt3$ (3 seeds) or 0. We run 200 GAs with the real settings on each and score each run by the *true* (noise-free) value of the configuration it selects (best of the last generation).
**Prediction / pass criterion.**
- (a) The mean regret (replica optimum − true value of the pick) shrinks monotonically as the noise shrinks: 1 seed > 3 seeds > noise-free.
- (b) Averaging 3 seeds removes at least a quarter of the regret that the noise causes, measured against the noise-free run.
""")

code(r"""
def replica(noise_sd, seed):
    lg = np.log2(GRID_B)
    def f(B, act):
        base = float(np.interp(math.log2(B), lg, M[ACTIVATIONS.index(act)]))
        return base + noise_sd * np.random.default_rng([seed, int(B), ACTIVATIONS.index(act)]).standard_normal()
    truth = lambda B, act: float(np.interp(math.log2(B), np.log2(GRID_B), M[ACTIVATIONS.index(act)]))
    return f, truth

def regret(noise_sd, n=200):
    out = []
    for s in range(n):
        f, truth = replica(noise_sd, 1000 + s)
        b = ga.run_ga(f, ga.GAConfig(pop_size=12, lifespan=3, n_generations=15, pm=1 / 11, seed=s)).best_of_last_generation()
        out.append(M.max() - truth(b["B"], b["act"]))
    return np.array(out)

def test_T10e():
    reg = {name: regret(sd) for name, sd in [("1 seed", SEED_SD), ("3 seeds", SD_MEAN), ("noise-free", 0.0)]}
    for k, v in reg.items():
        print(f"{k:10s} mean regret {v.mean():.4f}  (median {np.median(v):.4f}, 90th pct {np.quantile(v, 0.9):.4f})")
    r1, r3, r0 = (reg[k].mean() for k in ("1 seed", "3 seeds", "noise-free"))
    check("T10e regret shrinks with the noise: 1 seed > 3 seeds > noise-free", r1 > r3 > r0,
          f"{r1:.4f} > {r3:.4f} > {r0:.4f}")
    check("T10e 3 seeds remove >= 25% of the noise-induced regret", (r1 - r3) >= 0.25 * (r1 - r0),
          f"removed {100 * (r1 - r3) / (r1 - r0):.0f}% of the noise-induced regret")

test_T10e()
""")

md(r"""
<!-- result:t10e -->
**Result.** The simulation quantifies what §6.1 shows on the real problem. Part of the GA's regret is caused by the GA itself (small budget, no elitism), and that part is still there without noise. The rest is caused by noise, and averaging seeds reduces it. This is why the main run uses the 3-seed fitness.
""")

# =====================================================================================
md(r"""
## 6. GA on the real problem

**Settings:** $N=12$, lifespan $L=3$ (so 4 children per generation), 15 generations, $p_c=0.9$, $p_m=1/11$, windowed roulette ($\varepsilon=0.1$), seed 0. That is 12 + 15·4 = 72 births. A configuration that repeats is memoised, so it is not retrained.

### 6.1 Ablation: single-seed fitness
The same GA (same settings, same seed) with the fitness of **one** training seed. It shows on the real problem why the main run averages 3 seeds. Everything is cached, so the cell only replays it. The output compares it with the single-seed grid.
""")

code(r"""
obj1 = objective.with_seeds(1)
H1_PATH = CKPT / "ga_single_seed.json"
GA_CFG = ga.GAConfig(pop_size=12, lifespan=3, n_generations=15, pc=0.9, pm=1 / 11, scaling="window", seed=0)
if H1_PATH.exists() and not RETRAIN and json.loads(H1_PATH.read_text())["tag"] == objective.tag:
    H1 = ga.GAHistory.from_dict(json.loads(H1_PATH.read_text())["history"])
else:
    H1 = ga.run_ga(obj1, GA_CFG)
    H1_PATH.write_text(json.dumps({"tag": objective.tag, "n_seeds": 1, "history": H1.to_dict()}))
M1 = np.array([[recs[(a, B, 0)]["val_f1"] for B in GRID_B] for a in ACTIVATIONS])  # single-seed grid
b1 = H1.best_of_last_generation(); last1 = H1.generations[-1]
gap1 = M1.mean(1).max() - M1.mean(1).min()
print(f"single-seed grid: best {M1.max():.4f} ({ACTIVATIONS[np.unravel_index(M1.argmax(), M1.shape)[0]]}), "
      f"activation gap {gap1:.4f} = {gap1 / SEED_SD:.1f} seed SD")
print(f"GA pick (best of last generation): B={b1['B']} {b1['act']} F1={b1['fitness']:.4f}; best ever {H1.best_ever()}")
print(f"share of the pick's activation in the last generation: {last1['act'].count(b1['act']) / 12:.0%}; "
      f"mean fitness gen 0 -> last 5: {H1.mean_fitness()[0]:.4f} -> {H1.mean_fitness()[-5:].mean():.4f}")
""")

md(r"""
<!-- result:single -->
**Result of the single-seed ablation.**
- The pick is an outlier: a lone ReLU in a population that is 75 % tanh, at about 2 seed SDs below the single-seed grid optimum. The best configuration found (tanh, $B$=128) died of age in generation 9.
- Even the single-seed *ground truth* was misleading. Its best cell is tanh/128, whereas the 3-seed grid (T10) shows ReLU best at every $B$. With one seed, the population drifted towards tanh because tanh had a few lucky draws.
- The population mean barely moved, because the windowed roulette amplifies *whatever* differences exist, and with a single seed these are mostly noise.
- T9, T10b and T10e explain this quantitatively, and the main run below uses the 3-seed fitness.

### 6.2 Main run: 3-seed fitness
The history is stored in `checkpoints/ga_main.json`.
""")

code(r"""
GA_PATH = CKPT / "ga_main.json"
n_before = objective.n_trainings
t0 = time.time()
if GA_PATH.exists() and not RETRAIN and json.loads(GA_PATH.read_text())["tag"] == objective.tag \
        and json.loads(GA_PATH.read_text()).get("n_seeds") == N_SEEDS:
    HIST = ga.GAHistory.from_dict(json.loads(GA_PATH.read_text())["history"])
    print("GA history loaded from", GA_PATH)
else:
    HIST = ga.run_ga(objective, GA_CFG, progress=True)
    GA_PATH.write_text(json.dumps({"tag": objective.tag, "n_seeds": N_SEEDS, "history": HIST.to_dict()}))
print(f"distinct configurations evaluated: {HIST.n_fitness_calls} ({N_SEEDS} seeds each), new trainings now: {objective.n_trainings - n_before}, {time.time() - t0:.0f}s")
""")

code(r"""
gens = np.arange(len(HIST.generations))
fig, ax = plt.subplots(figsize=(6.2, 3.4))
F = [np.array(g["fitness"]) for g in HIST.generations]
ax.fill_between(gens, [f.min() for f in F], [f.max() for f in F], color=GRAY, alpha=0.15, lw=0, label="population range")
ax.plot(gens, HIST.mean_fitness(), "o-", color=COLORS[0], label="average fitness")
ax.plot(gens, HIST.best_fitness(), "s-", color=COLORS[1], label="highest fitness")
ax.axhline(M.max(), color=INK_2, ls=":", lw=1.2, label=f"grid optimum ({M.max():.4f})")
ax.set(xlabel="generation", ylabel="fitness = val macro-F1 (3 seeds)", title="GA: average and highest fitness per generation")
ax.legend(loc="lower right"); fig.tight_layout(); save_figure(fig, "p1_ga_fitness"); plt.show()

BEST = HIST.best_of_last_generation()
print(f"best vector of the last generation: B = {BEST['B']}, activation = {BEST['act']}, val F1 = {BEST['fitness']:.4f} (age {BEST['age']})")
print(f"best ever: {HIST.best_ever()}")
last = HIST.generations[-1]
print("last generation:", sorted(zip(np.round(last["fitness"], 4), last["B"], last["act"]), reverse=True))
""")

md(r"""
### T11: The GA winner against the ground truth
**What.** We compare the selected configuration with the 3-seed brute-force grid (T10), using the noise of the 3-seed fitness (T9) as the tolerance.
**Prediction / pass criterion.**
- (a) The GA's activation is the best grid activation.
- (b) Its fitness is within 2 SDs of the 3-seed fitness of the grid optimum (or above it: the GA can find a $B$ between the grid points).
- (c) The population converged on the activation: ≥ 75 % of the last generation share it, compared with 33 % at random.
- (d) The average fitness of the last 5 generations is higher than that of generation 0 (selection works on the real problem).
""")

code(r"""
def test_T11():
    best_act = ACTIVATIONS[int(np.argmax(M.max(1)))]
    check("T11a GA activation = best grid activation", BEST["act"] == best_act, f"GA {BEST['act']}, grid {best_act}")
    gap = M.max() - BEST["fitness"]
    check("T11b GA fitness within 2 SD of the grid optimum", gap <= 2 * SD_MEAN,
          f"GA {BEST['fitness']:.4f} vs grid {M.max():.4f}: gap {gap:+.4f} ({gap / SD_MEAN:+.1f} SD)")
    share = last["act"].count(BEST["act"]) / len(last["act"])
    check("T11c last generation converged on the activation (>= 75%)", share >= 0.75, f"{100 * share:.0f}% {BEST['act']}")
    m = HIST.mean_fitness()
    check("T11d mean fitness of last 5 generations > generation 0", m[-5:].mean() > m[0],
          f"gen 0: {m[0]:.4f}, last 5: {m[-5:].mean():.4f}")

test_T11()
""")

md(r"""
### T12: Reproducibility
**What.** We re-run the GA with the same seed against the (cached, deterministic) objective, and once with a stand-in fitness that is shifted by a constant.
**Prediction / pass criterion.**
- (a) The same seed gives an identical history (genomes, ages, fitness) and needs no new training.
- (b) Windowed roulette is shift-invariant, so adding 0.5 to every fitness value must give the identical search trajectory. This is a whole-algorithm version of T2d.
""")

code(r"""
def test_T12():
    n0 = objective.n_trainings
    h2 = ga.run_ga(objective, GA_CFG)
    same = all(g1[k] == g2[k] for g1, g2 in zip(HIST.generations, h2.generations) for k in ("genomes", "age", "fitness"))
    check("T12a same seed -> identical GA history", same and objective.n_trainings == n0,
          f"identical: {same}, new trainings: {objective.n_trainings - n0}")
    h3 = ga.run_ga(lambda B, a: objective(B, a) + 0.5, GA_CFG)
    same_traj = all(g1["genomes"] == g3["genomes"] for g1, g3 in zip(HIST.generations, h3.generations))
    check("T12b fitness + 0.5 -> identical trajectory (window is shift-invariant)", same_traj)

test_T12()
""")

# =====================================================================================
md(r"""
## 7. Final model and test F1

We retrain the selected configuration on **train + val** (9,517 samples). No validation data is left for early stopping, so we train for the **same number of epochs** at which the tuning runs reached their best val F1 (mean of the 3 seeds, rounded up).

**Edge case: transient SGD spikes.** With lr = 0.3 and small batches, plain SGD occasionally takes a step that breaks the model for a moment. The training F1 can drop sharply after one epoch and recover in the next. The tuning objective is immune, because it takes the best val F1 over all evaluations. A *final* model, however, is a single snapshot, so check F3 verifies that it ends on a plateau rather than inside a spike. Every sample is then seen equally often. The training F1 is measured on the train+val data after every epoch. The test set is used **once**, at the very end.
""")

code(r"""
best_rec = objective.evaluate_mean(BEST["B"], BEST["act"])
E_FINAL = int(math.ceil(best_rec["best_epoch"]))  # mean over the 3 tuning seeds
FINAL_PATH = CKPT / "ga_final.json"
if FINAL_PATH.exists() and not RETRAIN and json.loads(FINAL_PATH.read_text()).get("config") == [BEST["B"], BEST["act"], E_FINAL, objective.tag]:
    FINAL = json.loads(FINAL_PATH.read_text())
    print("final run loaded from", FINAL_PATH)
else:
    fr = train_model(data, BEST["B"], BEST["act"], lr=PROTOCOL.lr, epochs=E_FINAL, val_split=None, train_split="trainval",
                     track_train_f1=True, seed=objective.seed_for(BEST["B"], BEST["act"]), device=DEVICE)
    xt, yt = TEST.get(DEVICE)
    FINAL = {"config": [BEST["B"], BEST["act"], E_FINAL, objective.tag], "train_f1": fr.history["train_f1"],
             "epoch_loss": fr.history["epoch_loss"], "test_f1": macro_f1(yt, predict(fr.model, xt)),
             "test_acc": float((predict(fr.model, xt) == yt).float().mean()), "test_accesses": TEST.n_accesses}
    FINAL_PATH.write_text(json.dumps(FINAL))
print(f"B = {BEST['B']}, activation = {BEST['act']}, epochs = {E_FINAL}")
print(f"final training F1 = {FINAL['train_f1'][-1]:.4f} | TEST macro-F1 = {FINAL['test_f1']:.4f} (accuracy {FINAL['test_acc']:.4f})")
""")

code(r"""
def final_plot(final, best_f1, title, name):
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    ep = np.arange(1, len(final["train_f1"]) + 1)
    for a in (ax, ax.inset_axes([0.42, 0.36, 0.55, 0.40])):
        a.plot(ep, final["train_f1"], color=COLORS[0], label="training F1 (train+val)")
        a.axhline(final["test_f1"], color=COLORS[1], ls="--", lw=1.4, label=f"test F1 = {final['test_f1']:.4f}")
        a.axhline(best_f1, color=GRAY, ls=":", lw=1.4, label=f"val F1 during tuning (3 seeds) = {best_f1:.4f}")
    ax.set(xlabel="epoch", ylabel="macro-F1", title=title, ylim=(0, 1.03))
    a.set_ylim(0.95, 1.002); a.set_title("zoom 0.95-1.0", fontsize=8, fontweight="normal"); a.tick_params(labelsize=7)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); save_figure(fig, name); plt.show()

final_plot(FINAL, BEST["fitness"], f"Final model (GA): B = {BEST['B']}, {BEST['act']}", "p1_final_train")
tf = np.array(FINAL["train_f1"])
print("training F1 per epoch:", np.round(tf, 3).tolist())
check("F1  test set accessed exactly once (after tuning)", FINAL["test_accesses"] == 1, f"accesses = {FINAL['test_accesses']}")
check("F2  test F1 consistent with val F1 (|diff| < 0.03)", abs(FINAL["test_f1"] - BEST["fitness"]) < 0.03,
      f"test {FINAL['test_f1']:.4f} vs val {BEST['fitness']:.4f}")
spikes = [(i + 1, round(float(v), 3)) for i, v in enumerate(tf[1:], 1) if v < tf[i - 1] - 0.05]
check("F3  final model ends on a plateau, not in a transient SGD spike (last 3 epochs >= 0.99, spread < 0.005)",
      tf[-3:].min() >= 0.99 and np.ptp(tf[-3:]) < 0.005,
      f"last 3 epochs {np.round(tf[-3:], 4).tolist()}; transient drops > 0.05 seen at epochs {spikes}")
""")

# =====================================================================================
md(r"""
## 8. Non-standard plots

**(a) Genealogy and lifespan chart.** Every individual is a horizontal bar from its birth to its death, at the height of its batch size and coloured by activation. The thin lines connect it to its two roulette-selected parents. Age-based selection is visible directly, because every bar has the same length $L$. So is the convergence: the bars collapse onto one activation and a band of $B$. Selection shows in which individuals have many children (their outgoing lines).

**(b) Allele-frequency heatmap.** For each generation (x axis): the share of each activation (top 3 rows), and the frequency of a 1 at every bit of $u$ (MSB to LSB). Fixation shows up as a row turning solid 0 or 1. The high-order bits decide the octave of $B$ and should fix first (selection). Low-order bits barely change the fitness, so they fix only by chance, through drift and hitchhiking with fit parents. A fixed low-order bit therefore carries no information.
""")

code(r"""
def genealogy(h, ax, title=""):
    born, alive, cfg = {}, {}, h.config
    for g in h.generations:
        for i, B, a, f in zip(g["ids"], g["B"], g["act"], g["fitness"]):
            born.setdefault(i, g["gen"]); alive[i] = (g["gen"], B, a, f)
    parents = {b["id"]: b["parents"] for b in h.births}
    for i, (last_gen, B, a, f) in alive.items():
        ax.plot([born[i] - 0.4, last_gen + 0.4], [B, B], color=ACT_COLORS[a], lw=2.6, solid_capstyle="butt", alpha=0.9)
        for p in parents.get(i, []):
            pb = alive[p][1]
            ax.plot([born[i] - 1 + 0.4, born[i] - 0.4], [pb, B], color=GRAY, lw=0.5, alpha=0.5)
    ax.set(yscale="log", xlabel="generation", ylabel="batch size B", title=title)
    ax.set_yticks([16, 32, 64, 128, 256, 512, 1024], ["16", "32", "64", "128", "256", "512", "1024"])
    ax.legend(handles=[Line2D([], [], color=c, lw=3, label=a) for a, c in ACT_COLORS.items()], loc="upper right", ncol=3)

def allele_heatmap(h, ax, fig):
    G = [np.array(g["genomes"]) for g in h.generations]
    act = np.array([[np.mean(g[:, 0] == k) for g in G] for k in range(3)])
    bits = np.array([[g[:, j].mean() for g in G] for j in range(1, 11)])
    mat = np.vstack([act, bits])
    im = ax.imshow(mat, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax.axhline(2.5, color="white", lw=3)
    ax.set_yticks(range(13), [f"share {a}" for a in ACTIVATIONS] + [f"u bit {9 - j}" + (" (MSB)" if j == 0 else " (LSB)" if j == 9 else "") for j in range(10)])
    ax.set(xlabel="generation", title="Allele frequencies per generation"); ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04, label="share / frequency of 1")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
genealogy(HIST, axes[0], "Genealogy: lifespan bars and parent links")
allele_heatmap(HIST, axes[1], fig)
fig.tight_layout(); save_figure(fig, "p1_nonstandard"); plt.show()
""")

md(r"""
<!-- result:nonstandard -->
**Reading the plots.** The genealogy shows the age-based selection rule at work. Each bar spans $L=3$ generations (the founders 1 to 3), whatever its fitness. The parent links concentrate on a few fit individuals, and the population migrates onto the winning activation. The heatmap shows the same convergence at the level of the chromosome: which loci are fixed, and which are still being explored at the end.
""")

# =====================================================================================
md(r"""
## 9. Edge cases

| Edge case | Handling | Checked in |
|---|---|---|
| Data has 62 classes, the assignment asks for digits | filter labels 0 to 9 before splitting | D1 |
| Byte-identical duplicate images (20) | kept on the same side of the train/val split | D3 |
| 5 test images also occur in the training file | documented, test set not modified (≤ 0.5 % effect) | §1 |
| Leakage of test data into tuning | `TestSet` access counter: 0 during tuning, 1 at the end | D4, F1 |
| Invalid activation code in a 2-bit encoding | allele gene (3 values), no invalid codes; binary + repair kept as a control | T1e, T6 |
| Hidden operator bias (drift) | flat-landscape drift test, Markov prediction 2/5 | T6 |
| $B$ outside [16, 1024], non-integer $B$ | log mapping always valid; objective rejects anything else | T1a, T8d |
| Optimum on the boundary ($B$ = 16 or 1024) | both ends exactly reachable; GA finds moved optima | T1a, T5d |
| F1 values crowd near 1, so roulette is nearly uniform | windowed roulette; raw kept as an ablation | T2b, T5 |
| All fitness equal / zero / NaN | uniform selection, NaN = 0 | T2c |
| Population all of the same age | staggered initial ages | T4c |
| Best individual dies (no elitism) | log best-of-population and best-ever | T4e |
| Premature convergence | mutation $p_m = 1/11$ keeps the bit entropy > 0.3 | T7 |
| Fixed epochs unfair to large $B$ | convergence measured in SGD updates | §1, T10d |
| Training diverges (NaN loss) / collapses (dead ReLUs) | NaN: stop, flag, fitness 0; collapse: scored at chance level | T8c |
| Noisy fitness: seed SD ≈ size of the differences | fitness = mean of 3 seeds (SD/√3); noise used as the tolerance; impact simulated | T9, T10b, T10e, §6.1 |
| Repeated configurations | memo plus disk cache (no retraining) | T12a |
| Last partial mini-batch ($n \bmod B \neq 0$) | kept, so every sample is used once per epoch | `epoch_batches` |
| No validation data for the final model | same number of epochs as the tuning run | §7 |
| Transient SGD spikes (lr 0.3, small $B$) | fitness = best val F1 over evaluations; final model must end on a plateau | F3 |
""")

md("## 10. Summary of all checks")
code("summary()")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                               "language_info": {"name": "python"}})
nbf.write(nb, OUT)
print("wrote", OUT, len(cells), "cells")
