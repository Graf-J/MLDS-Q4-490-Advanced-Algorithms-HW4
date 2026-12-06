# Assignment 4: AutoML (Genetic Algorithm and Bayesian Optimization)

This assignment tunes the **mini-batch size B ∈ [16, 1024]** and the **hidden-layer activation ∈ {ReLU, sigmoid, tanh}** of an MLP. The MLP is trained with mini-batch SGD on the digits of Federated EMNIST, and the objective is the validation macro-F1. Part 1 is a hand-written Genetic Algorithm (roulette rule, one-point crossover, age-based selection); Part 2 is Bayesian Optimization. The report is [`report/report.pdf`](report/report.pdf).

## Setup

```bash
git clone https://github.com/Graf-J/MLDS-Q4-490-Advanced-Algorithms-HW4.git
cd MLDS-Q4-490-Advanced-Algorithms-HW4
uv sync                      # Python 3.14, PyTorch (CUDA 13.0 wheels; falls back to CPU), numpy, scipy, matplotlib,
                             # jupyter, bayesian-optimization (Part 2 only), scikit-learn (F1 test oracle + GP inside bayes_opt)
mkdir data                   # then copy the two data files into it (see "Data" below)
uv run jupyter lab
```

### Data (not in the repository)

The dataset (about 110 MB) is course material and is therefore not committed (`data/` is in `.gitignore`). Download it from Canvas. These are the **same files as in assignment 3** (Federated EMNIST, 62 classes, 100 clients), not the `train_X.npy`/`train_y.npy` files named in the assignment PDF. Place them like this:

```text
data/
├── train_data.npy    # 100 clients, used for the 80/20 train/val split
└── test_data.npy     # test set, used once per part for the final model
```

The code keeps only the digits (labels 0 to 9) and does the 80/20 split itself (`src/automl/data.py`), so no preprocessing is needed. With these exact files, the training cache in `checkpoints/` is reused, so both notebooks run in a few minutes. The cache file name contains a fingerprint of the training code, the protocol and the split (the validation indices). If any of them changes, a new cache is started and everything is retrained (about 1 hour on a GPU, considerably longer on a CPU). The data files are still needed with the cache: the notebooks load them for the data checks and for the objective tests (T8), which always train a few short models.

## How to run

1. `1_genetic_algorithm.ipynb` (Part 1, run it first: Part 2 compares against its results): *Run All*. It loads the cached training runs (`checkpoints/evals_<hash>.json`) and the GA history (`checkpoints/ga_main.json`), so it finishes in a few minutes. To recompute everything (about 1 hour on a GTX 1650), set `RETRAIN = True` in the setup cell or delete `checkpoints/`.
   - `<hash>` is a fingerprint of the training code, the training protocol and the data split. If any of them changes, a new cache file is used automatically, so stale results are never reused.
2. `2_bayesian_optimization.ipynb` (Part 2): *Run All*. It loads the BO run (`checkpoints/bo_main.json`, including the package's printed progress table), the synthetic BO studies (`checkpoints/bo_studies.json`) and the shared training cache. From scratch, the real BO run takes about 1 hour and the synthetic studies about 15 minutes (6 worker processes).
3. Every validation test is laid out the same way in the notebook:
   - a markdown cell with **What / Prediction / Pass criterion**,
   - a code cell that prints `[PASS]`/`[FAIL]` together with the measured numbers,
   - a **Result** cell.

   The last cell prints the summary of all checks.

## Structure

| Path | Content |
|---|---|
| `1_genetic_algorithm.ipynb` | Part 1: data checks, GA operator tests (T1 to T4), whole-GA tests on synthetic landscapes (T5 to T7), objective tests (T8 to T10), GA run (T11, T12), final model, non-standard plots, edge cases |
| `src/automl/data.py` | load the data, keep the digits, stratified 80/20 split (duplicates kept together), `TestSet` with access counter |
| `src/automl/model.py` | MLP 784 → 128 → activation → 10 |
| `src/automl/train.py` | mini-batch SGD, early stopping counted in SGD updates, macro-F1 |
| `src/automl/objective.py` | the black-box objective `f(B, activation)` = val macro-F1 at convergence, with a disk cache (shared by GA and BO) |
| `2_bayesian_optimization.ipynb` | Part 2: search-space and surrogate tests (B1, B2), BO on synthetic landscapes (B3 to B6), BO run on the real problem with its progress output (B7 to B9), final model, GA vs BO comparison, non-standard plot of the surrogate's belief, edge cases |
| `src/automl/ga.py` | Genetic Algorithm (encodings, roulette, one-point crossover, mutation, age-based selection, `run_ga`) |
| `src/automl/bo.py` | Bayesian Optimization with the `bayesian-optimization` package: search space (log2 B + categorical activation), noise-aware GP, `run_bo` with full call history |
| `src/automl/studies.py` | many-seed studies of GA, BO and random search on synthetic landscapes (parallel, cached) |
| `src/automl/synthetic.py` | synthetic landscapes with a known optimum (GA and BO validation) |
| `src/automl/landscape.py` | brute-force grid of 3 activations × 7 batch sizes (ground truth) |
| `src/automl/checks.py`, `plotting.py` | PASS/FAIL registry, figure style |
| `checkpoints/` | cached training runs, GA and BO histories, final models' curves, synthetic studies |
| `tools/` | scripts that generate the two notebooks (`build_nb1.py`, `build_nb2.py`) and the report's BO progress table (`progress_tex.py`) |
| `report/` | LaTeX report (`report.tex`, `sections/`, `figures/`) |

## Pseudo code

Notation:
- N: population size
- L: lifespan in generations
- λ = N / L: children per generation
- G: number of generations
- p_c: crossover probability
- p_m: mutation probability per locus
- f(B, a): objective

### Objective (shared by GA and BO, `src/automl/objective.py`, `train.py`)

```text
f(B, a):                                   # B ∈ [16, 1024] integer, a ∈ {relu, sigmoid, tanh}
    reject (B, a) outside the search space
    return mean over r = 0, 1, 2 of RUN(B, a, r)         # 3 seeds: noise SD 0.0026 → 0.0015

RUN(B, a, r):
    if (B, a, r) in cache: return cache[(B, a, r)]
    seed ← hash(base_seed, B, a, r)        # deterministic objective
    θ ← init MLP_a(seed);  t ← 0;  best ← -1;  bad ← 0
    repeat
        for each mini-batch b of a fresh permutation of the training data (last batch kept):
            θ ← θ − η ∇ CE(θ; b);   t ← t + 1
            if t mod 500 = 0:                            # progress counted in updates, not epochs
                if mean loss is NaN/inf: return 0        # diverged
                F ← macro-F1(θ, validation set)
                if F > best: best ← F, bad ← 0  else bad ← bad + 1
                if bad = 10 or t = 60 000: stop          # converged / capped
    cache[(B, a, r)] ← best;  return best
```

### Algorithm 1: Genetic Algorithm (Part 1, `src/automl/ga.py`)

```text
chromosome x = [a ∈ {0,1,2}] + [u_9 … u_0 ∈ {0,1}]   decode: B = round(16 · 64^(u/1023)), a ∈ (relu, sigmoid, tanh)

P ← N random chromosomes;  age_i ← i mod L         # staggered ages
fit_i ← f(decode(x_i))
for g = 1 … G:
    C ← ∅
    while |C| < λ:
        i, j ← ROULETTE(fit), ROULETTE(fit)          # parent selection
        c1, c2 ← ONE_POINT_CROSSOVER(x_i, x_j)
        C ← C ∪ {MUTATE(c1), MUTATE(c2)}             # up to λ children
    evaluate f for every child
    age ← age + 1 for every member of P
    remove the λ oldest members of P (ties at random)   # age-based survivor selection
    P ← P ∪ C with age 0
return the fittest member of the last population   # (best ever is logged too; age-based selection is not elitist)

ROULETTE(fit):
    w_i ← fit_i − min fit + ε (max fit − min fit)    # windowing (ε = 0.1); raw: w_i ← fit_i
    if Σ w = 0: w ← 1                                # all equal / zero → uniform
    r ← U[0, Σ w);  return the smallest k with Σ_{i≤k} w_i > r

ONE_POINT_CROSSOVER(x, y):
    with probability 1 − p_c: return x, y
    k ← uniform integer in {1, …, len(x) − 1}
    return x[:k] + y[k:],  y[:k] + x[k:]

MUTATE(x):
    with probability p_m: replace a by one of the two other activations (uniformly)
    flip every bit u_k independently with probability p_m
```

### Algorithm 2: Bayesian Optimization (Part 2, `src/automl/bo.py`, package `bayesian-optimization` 3.4)

```text
search space: x = log2 B ∈ [4, 10] (continuous),  a ∈ {relu, sigmoid, tanh} (categorical: one-hot, argmax in the kernel)
black box:    g(x, a) = f(round(2^x), a)          # same objective and cache as the GA; repeats are free

D ← ∅
for i = 1 … n_init (= 8):                          # random initial design
    (x, a) ← uniform random point;  D ← D ∪ {(x, a, g(x, a))}
for i = 1 … n_iter (= 39; total calls = GA's 47 distinct configurations):
    fit GP to D: kernel Matern-5/2 + WhiteKernel(σ²_noise), y normalised, hyperparameters by max. marginal likelihood
    (x, a) ← argmax UCB(x, a) = μ(x, a) + κ σ(x, a),   κ = 2.576      # acquisition, optimised by the package
    D ← D ∪ {(x, a, g(x, a))}
return the best observed (B, a)                    # also compared with the argmax of the GP posterior mean
```

## Sample output

All numbers are from the committed runs (`checkpoints/`). The notebooks print the full output.

### Part 1: Genetic Algorithm (`1_genetic_algorithm.ipynb`, §6.2 and §7)

```text
gen  0  mean 0.9574  best 0.9620  relu/sigmoid/tanh  1/ 3/ 8
gen  3  mean 0.9588  best 0.9621  relu/sigmoid/tanh  5/ 2/ 5
gen  7  mean 0.9615  best 0.9659  relu/sigmoid/tanh 12/ 0/ 0
gen 12  mean 0.9630  best 0.9667  relu/sigmoid/tanh 11/ 0/ 1
gen 15  mean 0.9628  best 0.9659  relu/sigmoid/tanh 10/ 1/ 1
distinct configurations evaluated: 47 (3 seeds each)
best vector of the last generation: B = 26, activation = relu, val F1 = 0.9659 (age 2)
best ever: B = 20, relu, val F1 = 0.9667 (generation 12)
final model (train+val, 45 epochs): test macro-F1 = 0.9754, accuracy = 0.9762, test accesses = 1
53/53 checks passed
```

### Part 2: Bayesian Optimization (`2_bayesian_optimization.ipynb`, §4 and §5)

The progress output of the package (first 13 of 47 calls; the first 8 are the random initial design):

```text
|   iter    |  target   |  log2_B   | activa... |
-------------------------------------------------
| 1         | 0.9554111 | 7.2928810 | sigmoid   |
| 2         | 0.9569982 | 9.0655944 | sigmoid   |
| 3         | 0.9571461 | 7.7413821 | tanh      |
| 4         | 0.9579337 | 6.6255232 | tanh      |
| 5         | 0.9666523 | 4.3402778 | relu      |
| 6         | 0.9587936 | 6.3006491 | tanh      |
| 7         | 0.9559812 | 8.8730123 | tanh      |
| 8         | 0.9587358 | 7.4082673 | sigmoid   |
| 9         | 0.9665177 | 4.0       | relu      |
| 10        | 0.9592009 | 4.0       | sigmoid   |
| 11        | 0.9637961 | 4.8498933 | relu      |
Data point [4. 1. 0. 0.] is not unique. 1 duplicates registered. Continuing ...
| 12        | 0.9665177 | 4.0       | relu      |
| 13        | 0.9559709 | 7.9313739 | sigmoid   |
...
```

```text
final hyperparameters found by BO (best observed): B = 18 (log2_B = 4.150), activation = relu, val F1 = 0.9683 (call 36)
GP with the noise fixed at the measured SD 0.0015: maximiser B = 17, activation = relu, mu = 0.9663 ± 0.0007
final model (train+val, 25 epochs): test macro-F1 = 0.9747, accuracy = 0.9752, test accesses = 1

                                                    GA          BO
selected B                                          26          18
selected activation                               relu        relu
val F1 (3 seeds)                                0.9659      0.9683
test F1                                         0.9754      0.9747
objective calls                                     72          47
distinct configurations (trainings / 3)             47          41
training time [min]                                 64          66
26/26 checks passed
```
