"""Builds hw-4/2_bayesian_optimization.ipynb (cells only; execute with nbconvert)."""

import sys
from pathlib import Path

import nbformat as nbf

OUT = Path(sys.argv[1])
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# Part 2: Bayesian Optimization for Hyperparameter Tuning

Tunes the same two hyperparameters as Part 1: the **mini-batch size $B \in [16, 1024]$** and the **hidden-layer activation $\in$ {ReLU, sigmoid, tanh}**. It uses the package [`bayesian-optimization`](https://github.com/bayesian-optimization/BayesianOptimization) (v3.4, `bayes_opt`), wrapped in `src/automl/bo.py`.

The black box is **the same objective as in Part 1**: the validation macro-F1 at convergence, averaged over 3 training seeds (`src/automl/objective.py`). It shares the same disk cache, so configurations that the grid or the GA already trained cost nothing.

**How to run.** Run `1_genetic_algorithm.ipynb` first: it creates the ground-truth grid and the GA results that this notebook compares against. Then *Run All*.
- With the cache this takes a few minutes.
- The synthetic studies are cached in `checkpoints/bo_studies.json` (about 30 min to recompute on 6 CPU processes).
- The BO run on the real problem is cached in `checkpoints/bo_main.json` (about 1 h to recompute on a GTX 1650).

**How to read the tests.** As in Part 1: **What / Prediction / Pass criterion**, then code printing `[PASS]`/`[FAIL]`, then a **Result** cell, with a summary at the end.

| Assignment item | Section |
|---|---|
| BO setup (search space, surrogate, acquisition, budget) | [§1](#1-setup) |
| Tests of the setup (B1, B2) | [§2](#2-tests-of-the-bo-setup) |
| Tests of BO on synthetic landscapes (B3 to B6) | [§3](#3-tests-of-bo-on-synthetic-landscapes) |
| **BO run: progress output and final hyperparameters**, B7 to B9 | [§4](#4-bo-on-the-real-problem) |
| **Final model: training F1 vs epochs, test F1** | [§5](#5-final-model-and-test-f1) |
| **GA vs BO comparison, pros and cons** | [§6](#6-comparison-ga-vs-bo) |
| Non-standard plot: the GP's belief over time | [§7](#7-non-standard-plot-the-surrogates-belief-over-time) |
| Edge cases | [§8](#8-edge-cases) |
| Summary of all checks | [§9](#9-summary-of-all-checks) |
""")

code(r"""
import contextlib, inspect, io, json, math, os, time, warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from scipy import stats

from automl import bo, ga, studies
from automl.checks import check, summary
from automl.data import load_digits
from automl.landscape import GRID_B, grid_landscape
from automl.model import ACTIVATIONS
from automl.objective import Objective, Protocol
from automl.plotting import ACT_COLORS, COLORS, GRAY, INK_2, save_figure, setup_style
from automl.train import macro_f1, predict, train_model

setup_style()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = Path("checkpoints")
STUDY_CACHE = CKPT / "bo_studies.json"
WORKERS = min(6, os.cpu_count() or 1)
RETRAIN = False

data, TEST = load_digits(val_frac=0.2, split_seed=0)
PROTOCOL = Protocol(lr=0.3, eval_every=500, patience=10, max_steps=60_000)
N_SEEDS = 3
objective = Objective(data, PROTOCOL, device=DEVICE, cache_dir=CKPT, n_seeds=N_SEEDS)
if RETRAIN:
    objective.cache = {}
    STUDY_CACHE.unlink(missing_ok=True)

# Ground truth and noise from Part 1 (cached).
grid = grid_landscape(objective, n_reps=N_SEEDS)
M = grid["mean"]
noise = {a: np.array([objective.evaluate(64, a, rep=r)["val_f1"] for r in range(5)]) for a in ACTIVATIONS}
SEED_SD = float(np.sqrt(np.mean([v.var(ddof=1) for v in noise.values()])))
SD_MEAN = SEED_SD / math.sqrt(N_SEEDS)
GA_MAIN = json.loads((CKPT / "ga_main.json").read_text())
GA_HIST = ga.GAHistory.from_dict(GA_MAIN["history"])
GA_FINAL = json.loads((CKPT / "ga_final.json").read_text())
print(f"device {DEVICE} | cached training runs {len(objective.cache)} | grid optimum {M.max():.4f} | "
      f"seed SD {SEED_SD:.4f} -> 3-seed SD {SD_MEAN:.4f} | GA evaluated {GA_HIST.n_fitness_calls} configurations")
""")

# =====================================================================================
md(r"""
## 1. Setup

**Search space as seen by the optimizer.**
- `log2_B` is a float in $[4, 10]$, mapped to $B = \text{round}(2^{x})$. This is the same log scale as the GA, so each octave of $B$ gets equal resolution, and the GP's single length scale stays meaningful over a 64-fold range.
- `activation` is a **categorical parameter**, which the package supports natively since v3: it is one-hot encoded, and its kernel rounds a relaxed one-hot to its argmax (Garrido-Merchán and Hernández-Lobato, 2020).

**Surrogate.** A Gaussian process with the package's Matérn-5/2 kernel and `normalize_y=True`.
- The package default `alpha=1e-6` treats every observation as exact.
- Our objective is noisy (seed SD ≈ 0.0026 per run, ≈ 0.0015 for the 3-seed mean), so we add a `WhiteKernel` whose noise level is fitted by maximum likelihood (`noise="white"`). B2 and B6 test whether this matters.

**Acquisition.** The package default, Upper Confidence Bound $\mu + \kappa\sigma$ with $\kappa=2.576$. Its exploration knob is tested in B4.

**Budget.**
- 8 random initial points, then BO iterations, for as many objective calls as the GA had *distinct* evaluations (§4).
- Repeated suggestions are allowed (`allow_duplicate_points=True`). They are free cache hits, so we count the *distinct* configurations trained as the real cost.
""")

code(r"""
print(inspect.getsource(bo.to_batch))
print(inspect.getsource(bo.make_optimizer))
""")

# =====================================================================================
md(r"""
## 2. Tests of the BO setup

### B1: The search-space mapping and the categorical kernel
**What.** We check the map from the optimizer's continuous space to our configurations, the package's random initial design, and the kernel transform.
**Prediction / pass criterion.**
- (a) `log2_B = 4` gives 16 and `10` gives 1024. The map is monotone, and **every integer** $B \in [16, 1024]$ is reachable (unlike the GA, where 582 values are reachable).
- (b) The random initial design is uniform over the activations (χ², p > 0.01) and uniform in $\log_2 B$, i.e. log-uniform in $B$ (KS, p > 0.01). This is the same prior as the GA's.
- (c) Kernel: a relaxed one-hot such as (0.3, 0.6, 0.1) is treated exactly like its argmax category (correlation 1), and different activations at the same $B$ have correlation < 1.
- (d) A 20-step BO run on a black box that *validates* every configuration (the real objective's `validate_config`) raises nothing: BO never proposes an invalid configuration.
""")

code(r"""
def test_B1():
    xs = np.linspace(4, 10, 200_001)
    Bs = np.array([bo.to_batch(x) for x in xs])
    reach = set(Bs.tolist())
    check("B1a log2_B -> B: ends exact, monotone, every integer 16..1024 reachable",
          bo.to_batch(4.0) == 16 and bo.to_batch(10.0) == 1024 and np.all(np.diff(Bs) >= 0) and reach == set(range(16, 1025)),
          f"{len(reach)} distinct B reachable")
    opt, _ = bo.make_optimizer(lambda B, a: 0.0, seed=0)
    samp = opt.random_sample(20_000)
    acts = np.array([ACTIVATIONS.index(s["activation"]) for s in samp])
    lx = np.array([s["log2_B"] for s in samp])
    p_act = stats.chisquare(np.bincount(acts, minlength=3)).pvalue
    p_x = stats.kstest((lx - 4) / 6, "uniform").pvalue
    check("B1b initial design uniform in activation and log2 B (log-uniform B)", p_act > 0.01 and p_x > 0.01,
          f"activation shares {np.round(np.bincount(acts) / len(acts), 3).tolist()} (p = {p_act:.2f}), log2 B KS p = {p_x:.2f}")
    opt.register({"log2_B": 6.0, "activation": "relu"}, 0.9)
    opt.register({"log2_B": 7.0, "activation": "tanh"}, 0.95)
    opt.predict({"log2_B": 6.5, "activation": "relu"})  # fits the GP
    k = opt._gp.kernel_
    X = np.array([[6.5, 0.3, 0.6, 0.1], [6.5, 0, 1, 0], [6.5, 1, 0, 0]])  # relaxed sigmoid, sigmoid, relu
    # k(X, Y) with Y given excludes the white-noise term, so these are pure Matern correlations
    corr_relaxed = k(X[:1], X[1:2])[0, 0] / k(X[1:2], X[1:2] + 0)[0, 0]
    corr_other = k(X[1:2], X[2:3])[0, 0] / k(X[1:2], X[1:2] + 0)[0, 0]
    check("B1c relaxed one-hot == its argmax; different activations correlate < 1",
          abs(corr_relaxed - 1) < 1e-6 and corr_other < 1, f"corr(relaxed, sigmoid) = {corr_relaxed:.3f}, corr(sigmoid, relu) = {corr_other:.3f}")
    calls, errors = [], 0
    def validating(B, a):
        nonlocal errors
        try:
            from automl.objective import validate_config
            validate_config(B, a)
        except (TypeError, ValueError):
            errors += 1
        calls.append((B, a))
        return -abs(math.log2(B) - 9.9) + (a == "relu")  # pushes towards the upper boundary
    bo.run_bo(validating, init_points=5, n_iter=15, seed=1)
    check("B1d BO never proposes an invalid configuration (incl. near the boundary)", errors == 0 and len(calls) == 20,
          f"{len(calls)} calls, {errors} invalid, max B proposed {max(c[0] for c in calls)}")

test_B1()
""")

md(r"""
<!-- result:b1 -->
**Result.** Because the categorical parameter is handled by the kernel transform, the acquisition optimizer can work in a continuous relaxation, but every proposal maps back to exactly one activation. There is one modelling assumption worth stating: the package uses **one length scale shared by $\log_2 B$ and the one-hot dimensions**. So the GP assumes that switching the activation changes $f$ about as much as moving $B$ by $\sqrt2$ times the length scale.
""")

md(r"""
### B2: Is the surrogate calibrated on the real objective?
**What.** Leave-one-out on the 21-cell ground-truth grid (3-seed means). We fit the GP on 20 cells, predict the 21st, and compute $z = (y-\mu)/\sigma$. Both noise models are compared: the package default (`alpha=1e-6`) and a fitted `WhiteKernel`.
**Prediction / pass criterion.**
- (a) For the model we use (white), the 95 % intervals cover ≥ 80 % of the held-out cells. A perfectly calibrated GP covers 95 %; with 21 cells, the standard error of the coverage is about 5 pp.
- (b) Its LOO prediction error (RMSE) is at most 3 × the noise SD of the 3-seed fitness. The GP cannot predict the noise, but it should not add much error on top of it.
""")

code(r"""
def loo(noise_model):
    pts = [(math.log2(B), a, M[ACTIVATIONS.index(a), j]) for a in ACTIVATIONS for j, B in enumerate(GRID_B)]
    z, err, kern = [], [], None
    for i in range(len(pts)):
        opt, _ = bo.make_optimizer(lambda B, a: 0.0, seed=0, noise=noise_model)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for j, (x, a, y) in enumerate(pts):
                if j != i:
                    opt.register({"log2_B": x, "activation": a}, y)
            m, s = opt.predict({"log2_B": pts[i][0], "activation": pts[i][1]}, return_std=True)
        z.append((pts[i][2] - m) / s); err.append(pts[i][2] - m); kern = opt._gp.kernel_
    z, err = np.array(z), np.array(err)
    return {"coverage": float(np.mean(np.abs(z) < 1.96)), "mean_abs_z": float(np.abs(z).mean()),
            "rmse": float(np.sqrt(np.mean(err**2))), "kernel": str(kern)}

def test_B2():
    res = {m: loo(m) for m in ("default", "white")}
    for m, r in res.items():
        print(f"{m:8s} coverage {r['coverage']:.2f} | mean |z| {r['mean_abs_z']:.2f} | RMSE {r['rmse']:.4f} | {r['kernel']}")
    w = res["white"]
    check("B2a 95% LOO intervals cover >= 80% of the grid cells", w["coverage"] >= 0.8, f"coverage {w['coverage']:.2f}")
    check("B2b LOO RMSE <= 3x the noise SD of the 3-seed fitness", w["rmse"] <= 3 * SD_MEAN,
          f"RMSE {w['rmse']:.4f} vs 3 SD = {3 * SD_MEAN:.4f}")
    return res

B2 = test_B2()
""")

md(r"""
<!-- result:b2 -->
**Result.** See the numbers above. With only 21 points, maximum likelihood can hardly separate "noise" from "short length scale". When the fitted white-noise level ends up at its lower bound, the two models coincide on the real data. B6 therefore tests the noise model where the truth is known.
""")

# =====================================================================================
md(r"""
## 3. Tests of BO on synthetic landscapes

These use the same synthetic landscapes as Part 1 T5, whose optimum is known: $f = 0.90 + 0.08\,\ell(a)\exp(-(\log_2 B-\log_2 B^*)^2/(2\cdot0.4^2))$.
- BO gets 8 random + 42 BO calls (50 in total).
- The GA uses its real settings (72 births, about 50 distinct evaluations).
- Random search gets 50 distinct evaluations.

The x axis of all comparisons is the number of **distinct configurations evaluated**, which is the cost (a training run). Runs are parallel over seeds and cached.

### B3: BO finds a known optimum with fewer trainings than the GA and random search
**Prediction / pass criterion.**
- (a) BO's median number of distinct evaluations until the optimum is first evaluated (right activation, within ±0.25 octaves of $B^*$) is smaller than the GA's and random search's.
- (b) BO's final pick (best observed) is the optimum in ≥ 90 % of the 30 runs.
- (c) Moving the optimum to the edges ($B^*=16$, $B^*=1024$) or to another activation (sigmoid): hit rate ≥ 80 % each.
""")

code(r"""
SPEC = {"kind": "peak", "B_opt": 96, "act": "tanh", "width": 0.4, "noise": 0.0}
BO_KW = {"init_points": 8, "n_iter": 42}
SEEDS = range(30)

def pick_hit(run, opt):
    B, a, _ = run["pick"]
    return a == opt[1] and abs(math.log2(B) - math.log2(opt[0])) <= 0.25

def test_B3():
    runs = {"BO": studies.study("bo", SPEC, SEEDS, BO_KW, WORKERS, STUDY_CACHE),
            "GA": studies.study("ga", SPEC, SEEDS, {}, WORKERS, STUDY_CACHE),
            "random": studies.study("random", SPEC, SEEDS, {"n_evals": 50}, WORKERS, STUDY_CACHE)}
    fh = {k: np.array([studies.first_hit(r) for r in v]) for k, v in runs.items()}
    for k in runs:
        print(f"{k:7s} median distinct evals to first hit {np.median(fh[k]):5.1f} | found within budget {np.mean(np.isfinite(fh[k])):.2f} | "
              f"pick = optimum {np.mean([pick_hit(r, (96, 'tanh')) for r in runs[k]]):.2f} | distinct evals {np.mean([len(r['distinct']) for r in runs[k]]):.1f}")
    check("B3a BO needs the fewest trainings to find the optimum (median)",
          np.median(fh["BO"]) < np.median(fh["GA"]) and np.median(fh["BO"]) < np.median(fh["random"]),
          ", ".join(f"{k} {np.median(v):.1f}" for k, v in fh.items()))
    hit = np.mean([pick_hit(r, (96, "tanh")) for r in runs["BO"]])
    check("B3b BO's final pick is the optimum in >= 90% of runs", hit >= 0.9, f"{hit:.2f}")
    moved = {}
    for o in [(16, "tanh"), (1024, "tanh"), (96, "sigmoid")]:
        rr = studies.study("bo", {**SPEC, "B_opt": o[0], "act": o[1]}, range(20), BO_KW, WORKERS, STUDY_CACHE)
        moved[o] = np.mean([pick_hit(r, o) for r in rr])
    check("B3c optimum at the edges / other activation: hit rate >= 0.8 each", min(moved.values()) >= 0.8,
          ", ".join(f"B*={o[0]} {o[1]}: {v:.2f}" for o, v in moved.items()))
    return runs

B3 = test_B3()
""")

code(r"""
fig, ax = plt.subplots(figsize=(6.2, 3.3))
n = 50
for (k, rr), c in zip(B3.items(), [COLORS[0], COLORS[1], GRAY]):
    curves = np.array([studies.best_so_far_curve(r, n) for r in rr])
    xs = np.arange(1, n + 1)
    ax.plot(xs, np.median(curves, 0), color=c, label=k)
    ax.fill_between(xs, np.quantile(curves, 0.25, 0), np.quantile(curves, 0.75, 0), color=c, alpha=0.15, lw=0)
ax.axhline(0.98, color=INK_2, ls=":", lw=1.2, label="optimum")
ax.set(xlabel="distinct configurations evaluated (= trainings)", ylabel="true value of best so far",
       title="Synthetic peak: best so far (median, IQR over 30 seeds)", ylim=(0.9, 0.985))
ax.legend(loc="lower right"); fig.tight_layout(); save_figure(fig, "p2_synthetic_curves"); plt.show()
""")

md(r"""
<!-- result:b3 -->
**Result.**
- BO's sample efficiency is clearly visible: it reaches the optimum after a handful of trainings, while the GA and random search need several times more.
- BO also stops spending new trainings once it is confident: it re-proposes the optimum, so its curve ends after fewer than 50 distinct evaluations.
- Optima at the boundaries are found as well. UCB likes to probe the boundaries, because the uncertainty is largest there.
""")

md(r"""
### B4: The exploration knob κ behaves as theory says
**What.** UCB = $\mu + \kappa\sigma$. We run 20 seeds each with $\kappa \in \{0.1, 2.576, 10\}$ on the synthetic peak.
**Prediction / pass criterion.** Larger κ means more exploration:
- (a) The number of distinct configurations among the 50 calls increases with κ. A small κ re-proposes the incumbent.
- (b) The spread (SD) of $\log_2 B$ over the BO-phase proposals increases with κ.
- (c) Robustness: the default and the large κ find the optimum in ≥ 80 % of runs. κ = 0.1 is almost greedy: it should get stuck on the best random point and hit the narrow peak less often than the default.
""")

code(r"""
def test_B4():
    res = {}
    for kappa in (0.1, 2.576, 10.0):
        rr = studies.study("bo", SPEC, range(20), {**BO_KW, "kappa": kappa}, WORKERS, STUDY_CACHE)
        res[kappa] = {"distinct": np.mean([len(r["distinct"]) for r in rr]),
                      "spread": np.mean([np.std(r["log2_B"][8:]) for r in rr]),
                      "hit": np.mean([pick_hit(r, (96, "tanh")) for r in rr])}
        print(f"kappa {kappa:6.3f}: distinct configurations {res[kappa]['distinct']:5.1f} | SD of log2 B (BO phase) {res[kappa]['spread']:.2f} | hit rate {res[kappa]['hit']:.2f}")
    d = [res[k]["distinct"] for k in res]; s = [res[k]["spread"] for k in res]
    check("B4a distinct configurations increase with kappa", d[0] < d[1] < d[2], " < ".join(f"{v:.1f}" for v in d))
    check("B4b spread of proposals increases with kappa", s[0] < s[1] < s[2], " < ".join(f"{v:.2f}" for v in s))
    check("B4c default and large kappa robust (>= 80%); kappa = 0.1 gets stuck more often",
          res[2.576]["hit"] >= 0.8 and res[10.0]["hit"] >= 0.8 and res[0.1]["hit"] < res[2.576]["hit"],
          ", ".join(f"{k}: {r['hit']:.2f}" for k, r in res.items()))

test_B4()
""")

md(r"""
<!-- result:b4 -->
**Result.** κ is a real exploration knob: proposals spread out and the number of distinct configurations grows with it.
- With κ = 0.1, UCB is almost pure exploitation. After the 8 random points it keeps re-proposing the best point found so far (only about 12 distinct configurations in 50 calls). If no random point landed near the narrow peak, it never finds it.
- This is the classic failure of greedy BO, and the reason the default κ = 2.576 has a large exploration term.
- κ = 10 finds the optimum just as reliably, but trains about 70 % more distinct configurations: robustness bought with cost.
""")

md(r"""
### B5: No false focus on a flat landscape
**What.** On a constant function, the GP posterior mean is flat, so UCB is driven only by $\sigma$ and should fill the space. We run 20 seeds and pool the BO-phase proposals.
**Prediction / pass criterion.**
- (a) No activation is preferred (χ², p > 0.01). This is the BO counterpart of the GA drift test T6.
- (b) No region of $\log_2 B$ is ignored: each sixth of $[4, 10]$ receives ≥ 5 % of the proposals.
- (c) Observation, not a pass criterion: the share of proposals *at the boundaries* ($\log_2 B$ within 0.05 of 4 or 10) compared with the 1.7 % expected under uniform sampling. UCB tends to probe the edges because $\sigma$ is largest there.
""")

code(r"""
def test_B5():
    rr = studies.study("bo", {"kind": "flat"}, range(20), BO_KW, WORKERS, STUDY_CACHE)
    acts = [a for r in rr for a in r["acts"][8:]]
    lx = np.array([x for r in rr for x in r["log2_B"][8:]])
    cnt = np.array([acts.count(a) for a in ACTIVATIONS])
    p = stats.chisquare(cnt).pvalue
    check("B5a flat landscape: no activation preferred", p > 0.01, f"counts {cnt.tolist()}, chi2 p = {p:.2f}")
    sixth = np.histogram(lx, bins=6, range=(4, 10))[0] / len(lx)
    check("B5b every sixth of the log2 B range gets >= 5% of the proposals", sixth.min() >= 0.05, f"shares {np.round(sixth, 3).tolist()}")
    edge = np.mean((lx < 4.05) | (lx > 9.95))
    print(f"share of proposals at the boundaries: {edge:.3f} (uniform: {0.1 / 6:.3f})")
    return edge

B5_EDGE = test_B5()
""")

md(r"""
### B6: The noise model matters when the objective is noisy
**What.** The same peak, plus Gaussian noise fixed per configuration (like our seeded objective). The noise SD is $\sigma = 0.012$, so that noise/landscape range ≈ 0.15, the ratio measured on the real problem (3-seed SD 0.0015 over a grid range of about 0.011). We compare the package default (`alpha=1e-6`, interpolates the noise) with the fitted `WhiteKernel`, 20 seeds each, and score each run by the true value of its final pick.
**Prediction / pass criterion.**
- (a) Mean regret (optimum − true value of the pick) with `white` ≤ with `default`.
- (b) **BO's own samples do not identify the noise level.** Two properties of the setting bias the maximum-likelihood noise estimate downwards: BO clusters its samples near the incumbent, where "noise" and "a short length scale" explain the data equally well, and the noise is *frozen* per configuration, so a repeated proposal returns the identical value (evidence of zero noise for a `WhiteKernel`). On 5 BO runs (50 calls each), the noise SD fitted on BO's samples, converted back to F1 units, is below the estimate from a random design on every seed, and below $\sigma/3$ on at least one seed.
- (c) Control: the same fit on a **space-filling** design (60 uniform random points, same 5 noisy landscapes) recovers $\sigma$ within a factor of 1.5 every time. This shows that the bias in (b) comes from BO's samples, not from the GP code.
""")

code(r"""
def test_B6():
    spec = {**SPEC, "noise": 0.012}
    res = {m: studies.study("bo", spec, range(20), {**BO_KW, "noise": m}, WORKERS, STUDY_CACHE) for m in ("default", "white")}
    reg = {m: np.mean([0.98 - r["pick"][2] for r in rr]) for m, rr in res.items()}
    print("mean regret of the final pick:", {m: round(v, 4) for m, v in reg.items()})
    check("B6a noise-aware GP picks at least as well as the noise-free default", reg["white"] <= reg["default"],
          f"white {reg['white']:.4f} vs default {reg['default']:.4f}")
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel
    def ml_sigma(X, y):
        gp = GaussianProcessRegressor(Matern(nu=2.5) + WhiteKernel(0.1, (1e-6, 1.0)), normalize_y=True,
                                      n_restarts_optimizer=5, random_state=0).fit(X, y)
        return math.sqrt(gp.kernel_.k2.noise_level) * np.std(y)  # normalize_y: noise level is in units of std(y)^2
    rows = []
    for sd in range(5):
        f, _ = studies.landscape({**spec, "noise_seed": sd})
        o, hh = bo.run_bo(f, seed=sd, **BO_KW)
        bo_sig = ml_sigma(bo.features([q["log2_B"] for q in hh.steps], [q["act"] for q in hh.steps]), hh.targets)
        rng = np.random.default_rng(sd)
        lx, aa = rng.uniform(4, 10, 60), [ACTIVATIONS[j] for j in rng.integers(0, 3, 60)]
        y = np.array([f(bo.to_batch(x), a) for x, a in zip(lx, aa)])
        n_rep = len(hh.steps) - len({(q["B"], q["act"]) for q in hh.steps})
        rows.append((bo_sig, ml_sigma(bo.features(lx, aa), y), n_rep))
        print(f"seed {sd}: sigma fitted on BO's samples {rows[-1][0]:.4f} ({n_rep} repeated proposals) | on 60 random points {rows[-1][1]:.4f}  (true 0.0120)")
    bos, rnd = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    check("B6b BO's samples underestimate the noise (below the random design 5/5, below sigma/3 at least once)",
          np.all(bos < rnd) and bos.min() < 0.012 / 3,
          f"BO samples {np.round(bos, 4).tolist()} vs random design {np.round(rnd, 4).tolist()} (true 0.0120)")
    check("B6c control: on a space-filling design the noise is recovered (within x1.5, 5/5 seeds)",
          np.all((rnd >= 0.012 / 1.5) & (rnd <= 0.012 * 1.5)), f"random design {np.round(rnd, 4).tolist()}")

test_B6()
""")

md(r"""
<!-- result:b6 -->
**Result.**
- (a) On a noisy objective, the noise-free default GP has to explain the noise with wiggles (a short length scale), and it picks noise peaks. The white-noise model smooths over part of it, and its picks are slightly better.
- (b, c) On BO's own samples, the fitted noise is unreliable and biased low: from 0 to about the true value, depending on the seed. The runs with many repeated proposals have the lowest estimates. The same fit on a space-filling design recovers $\sigma$, so the GP code is correct; the samples are the problem:
  1. BO concentrates its samples near the incumbent. Locally, "noise" and "a short length scale" then explain the data equally well, and maximum likelihood often prefers the wiggly, noise-free explanation.
  2. Our noise is *frozen* per configuration: the seeds are derived from $(B, a)$, as in the real objective. A repeated proposal therefore returns the *identical* value, which looks like evidence of zero noise to a `WhiteKernel` (it assumes independent noise per observation).
- **Consequence for the real run (§4):** the fitted noise collapses to its lower bound there as well, so the surrogate interpolates. We therefore do not trust its posterior mean blindly. B7d refits the GP with the noise SD *fixed* at the value measured in Part 1 (T9), on the distinct configurations only. This is the principled fix: the noise was measured, so it need not be estimated. Using it during the search is listed under future work.
""")

# =====================================================================================
md(r"""
## 4. BO on the real problem

- **Budget:** 8 random initial points plus BO iterations, for **as many objective calls as the GA had distinct evaluations**.
- **Seed:** `random_state=0`.
- **Output:** the package prints its progress table (verbose=2). The table is stored with the run, so it is shown even when the run is loaded from the cache. In the table, magenta rows mark a new best.
""")

code(r"""
BO_PATH = CKPT / "bo_main.json"
N_CALLS = GA_HIST.n_fitness_calls
BO_REAL_KW = {"init_points": 8, "n_iter": N_CALLS - 8, "seed": 0, "noise": "white", "acq": "ucb", "kappa": 2.576}
n_before, t0 = objective.n_trainings, time.time()
if BO_PATH.exists() and not RETRAIN and json.loads(BO_PATH.read_text()).get("key") == [objective.tag, N_SEEDS, BO_REAL_KW]:
    saved = json.loads(BO_PATH.read_text())
    BO_HIST = bo.BOHistory.from_dict(saved["history"]); PROGRESS = saved["progress"]
    print("BO run loaded from", BO_PATH)
else:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _opt, BO_HIST = bo.run_bo(objective, verbose=2, **BO_REAL_KW)
    PROGRESS = buf.getvalue()
    BO_PATH.write_text(json.dumps({"key": [objective.tag, N_SEEDS, BO_REAL_KW], "history": BO_HIST.to_dict(), "progress": PROGRESS}))
print(PROGRESS)
print(f"objective calls {len(BO_HIST.steps)} | distinct configurations {len({(s['B'], s['act']) for s in BO_HIST.steps})} | "
      f"new trainings now {objective.n_trainings - n_before} | {time.time() - t0:.0f}s | GP warnings recorded: {BO_HIST.config.get('n_warnings')}")
""")

code(r"""
BO_BEST = BO_HIST.best()
print(f"final hyperparameters found by BO (best observed): B = {BO_BEST['B']} (log2_B = {BO_BEST['log2_B']:.3f}), "
      f"activation = {BO_BEST['act']}, val F1 = {BO_BEST['target']:.4f} (call {BO_BEST['i'] + 1})")
# The GP's own opinion: posterior mean maximiser on a fine grid (robust to a lucky noisy observation)
opt_fit, _ = bo.make_optimizer(lambda B, a: 0.0, seed=0, noise="white")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for s in BO_HIST.steps:
        opt_fit.register({"log2_B": s["log2_B"], "activation": s["act"]}, s["target"])
    xs = np.linspace(4, 10, 241)
    post = {a: opt_fit.predict([{"log2_B": x, "activation": a} for x in xs], return_std=True) for a in ACTIVATIONS}
pm_a, pm_i = max(((a, int(np.argmax(post[a][0]))) for a in ACTIVATIONS), key=lambda t: post[t[0]][0][t[1]])
print(f"BO's own GP (fitted noise): posterior-mean maximiser B = {bo.to_batch(xs[pm_i])}, activation = {pm_a}, "
      f"mu = {post[pm_a][0][pm_i]:.4f} ± {post[pm_a][1][pm_i]:.4f}")
print("   fitted kernel:", opt_fit._gp.kernel_, " <- noise at its lower bound: the GP interpolates (see B6)")
kn_post, kn_kernel = bo.known_noise_posterior(BO_HIST.steps, SD_MEAN, xs)
KN_A, kn_i = max(((a, int(np.argmax(kn_post[a][0]))) for a in ACTIVATIONS), key=lambda t: kn_post[t[0]][0][t[1]])
KN_B, KN_MU, KN_SD = bo.to_batch(xs[kn_i]), float(kn_post[KN_A][0][kn_i]), float(kn_post[KN_A][1][kn_i])
print(f"GP with the noise fixed at the measured SD {SD_MEAN:.4f}: maximiser B = {KN_B}, activation = {KN_A}, mu = {KN_MU:.4f} ± {KN_SD:.4f}")
print("   kernel:", kn_kernel, "| per activation max mu:", {a: round(float(kn_post[a][0].max()), 4) for a in ACTIVATIONS})
""")

md(r"""
### B7: The BO winner against the ground truth and the GA
**Prediction / pass criterion.**
- (a) BO's activation is the best grid activation.
- (b) Its fitness is within 2 SD of the 3-seed fitness of the grid optimum (or above it).
- (c) In the BO phase, ≥ 50 % of the proposals use the winning activation (exploitation of the learned landscape; the share at random is 33 %).
- (d) A GP with the noise SD **fixed at the measured value** (Part 1 T9: 0.0015, because the fitted noise collapsed, see B6), fitted on the distinct configurations, has its posterior-mean maximiser at the same activation as the best observed point. Its mean at the maximiser is within 2 SD of the grid optimum. This makes the selection robust to a lucky noisy observation (winner's curse).
""")

code(r"""
def test_B7():
    best_act = ACTIVATIONS[int(np.argmax(M.max(1)))]
    check("B7a BO activation = best grid activation", BO_BEST["act"] == best_act, f"BO {BO_BEST['act']}, grid {best_act}")
    gap = M.max() - BO_BEST["target"]
    check("B7b BO fitness within 2 SD of the grid optimum", gap <= 2 * SD_MEAN,
          f"BO {BO_BEST['target']:.4f} vs grid {M.max():.4f}: gap {gap:+.4f} ({gap / SD_MEAN:+.1f} SD)")
    bo_phase = [s for s in BO_HIST.steps if s["phase"] == "bo"]
    share = np.mean([s["act"] == BO_BEST["act"] for s in bo_phase])
    check("B7c BO phase exploits the winning activation (>= 50%)", share >= 0.5, f"{100 * share:.0f}% of {len(bo_phase)} proposals")
    check("B7d known-noise posterior-mean maximiser: same activation, mean within 2 SD of the grid optimum",
          KN_A == BO_BEST["act"] and abs(KN_MU - M.max()) <= 2 * SD_MEAN,
          f"posterior: {KN_A}, B = {KN_B}, mu = {KN_MU:.4f} ± {KN_SD:.4f} | observed best {BO_BEST['target']:.4f} "
          f"(optimism {BO_BEST['target'] - KN_MU:+.4f} = {(BO_BEST['target'] - KN_MU) / SD_MEAN:.1f} SD) | grid optimum {M.max():.4f}")

test_B7()
""")

md(r"""
### B8 and B9: Reproducibility and budget accounting
**Prediction / pass criterion.**
- (B8) The same `random_state` gives the identical sequence of proposals, and with the cache there are no new trainings.
- (B9) Every repeated proposal is a cache hit. The number of trainings is therefore exactly (number of distinct configurations not trained before) × 3 seeds, and the package never raises `NotUniqueError`.
""")

code(r"""
def test_B8_B9():
    n0 = objective.n_trainings
    with contextlib.redirect_stdout(io.StringIO()):
        _, h2 = bo.run_bo(objective, verbose=0, **BO_REAL_KW)
    same = [(s["B"], s["act"], s["target"]) for s in h2.steps] == [(s["B"], s["act"], s["target"]) for s in BO_HIST.steps]
    check("B8  same seed -> identical BO run, no new trainings", same and objective.n_trainings == n0,
          f"identical: {same}, new trainings {objective.n_trainings - n0}")
    keys = [(s["B"], s["act"]) for s in BO_HIST.steps]
    n_dup = len(keys) - len(set(keys))
    check("B9  repeated proposals resolved by the cache (no NotUniqueError)", len(h2.steps) == len(BO_HIST.steps),
          f"{len(keys)} calls, {len(set(keys))} distinct, {n_dup} repeats (free)")

test_B8_B9()
""")

# =====================================================================================
md(r"""
## 5. Final model and test F1

The same procedure as for the GA (Part 1 §7): retrain on train + val, for the mean number of epochs at which the 3 tuning seeds reached their best val F1, then evaluate on the test set **once**.
""")

code(r"""
best_rec = objective.evaluate_mean(BO_BEST["B"], BO_BEST["act"])
E_FINAL = int(math.ceil(best_rec["best_epoch"]))
FINAL_PATH = CKPT / "bo_final.json"
key = [BO_BEST["B"], BO_BEST["act"], E_FINAL, objective.tag, N_SEEDS]
if FINAL_PATH.exists() and not RETRAIN and json.loads(FINAL_PATH.read_text()).get("config") == key:
    FINAL = json.loads(FINAL_PATH.read_text())
    print("final run loaded from", FINAL_PATH)
else:
    fr = train_model(data, BO_BEST["B"], BO_BEST["act"], lr=PROTOCOL.lr, epochs=E_FINAL, val_split=None, train_split="trainval",
                     track_train_f1=True, seed=objective.seed_for(BO_BEST["B"], BO_BEST["act"]), device=DEVICE)
    xt, yt = TEST.get(DEVICE)
    pred = predict(fr.model, xt)
    FINAL = {"config": key, "train_f1": fr.history["train_f1"], "test_f1": macro_f1(yt, pred),
             "test_acc": float((pred == yt).float().mean()), "test_accesses": TEST.n_accesses}
    FINAL_PATH.write_text(json.dumps(FINAL))
print(f"B = {BO_BEST['B']}, activation = {BO_BEST['act']}, epochs = {E_FINAL}")
print(f"final training F1 = {FINAL['train_f1'][-1]:.4f} | TEST macro-F1 = {FINAL['test_f1']:.4f} (accuracy {FINAL['test_acc']:.4f})")

fig, ax = plt.subplots(figsize=(6.2, 3.3))
ep = np.arange(1, len(FINAL["train_f1"]) + 1)
for a in (ax, ax.inset_axes([0.42, 0.36, 0.55, 0.40])):
    a.plot(ep, FINAL["train_f1"], color=COLORS[0], label="training F1 (train+val)")
    a.axhline(FINAL["test_f1"], color=COLORS[1], ls="--", lw=1.4, label=f"test F1 = {FINAL['test_f1']:.4f}")
    a.axhline(BO_BEST["target"], color=GRAY, ls=":", lw=1.4, label=f"val F1 during tuning (3 seeds) = {BO_BEST['target']:.4f}")
ax.set(xlabel="epoch", ylabel="macro-F1", title=f"Final model (BO): B = {BO_BEST['B']}, {BO_BEST['act']}", ylim=(0, 1.03))
a.set_ylim(0.95, 1.002); a.set_title("zoom 0.95-1.0", fontsize=8, fontweight="normal"); a.tick_params(labelsize=7)
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout(); save_figure(fig, "p2_final_train"); plt.show()
tf = np.array(FINAL["train_f1"])
print("training F1 per epoch:", np.round(tf, 3).tolist())
check("F1  test set accessed exactly once (after tuning)", FINAL["test_accesses"] == 1, f"accesses = {FINAL['test_accesses']}")
check("F2  test F1 consistent with val F1 (|diff| < 0.03)", abs(FINAL["test_f1"] - BO_BEST["target"]) < 0.03,
      f"test {FINAL['test_f1']:.4f} vs val {BO_BEST['target']:.4f}")
check("F3  final model ends on a plateau, not in a transient SGD spike (last 3 epochs >= 0.99, spread < 0.005)",
      tf[-3:].min() >= 0.99 and np.ptp(tf[-3:]) < 0.005, f"last 3 epochs {np.round(tf[-3:], 4).tolist()}")
""")

# =====================================================================================
md(r"""
## 6. Comparison: GA vs BO

Both methods use the same objective, the same cache and the same number of objective calls, so their costs are directly comparable. "Training time" adds up the cached run times of the configurations each method evaluated (3 seeds each), whatever was cached when the method actually ran.
""")

code(r"""
def cost(configs):
    recs = [objective.evaluate(B, a, rep=r) for B, a in configs for r in range(N_SEEDS)]
    return sum(r["seconds"] for r in recs) / 60

ga_cfgs = sorted({(B, a) for g in GA_HIST.generations for B, a in zip(g["B"], g["act"])})
bo_cfgs = sorted({(s["B"], s["act"]) for s in BO_HIST.steps})
GA_BEST = GA_HIST.best_of_last_generation()
rows = [("selected B", GA_BEST["B"], BO_BEST["B"]), ("selected activation", GA_BEST["act"], BO_BEST["act"]),
        ("val F1 (3 seeds)", f"{GA_BEST['fitness']:.4f}", f"{BO_BEST['target']:.4f}"),
        ("test F1", f"{GA_FINAL['test_f1']:.4f}", f"{FINAL['test_f1']:.4f}"),
        ("objective calls", sum(1 for _ in GA_HIST.births) + 12, len(BO_HIST.steps)),
        ("distinct configurations (trainings / 3)", len(ga_cfgs), len(bo_cfgs)),
        ("training time [min]", f"{cost(ga_cfgs):.0f}", f"{cost(bo_cfgs):.0f}"),
        ("best observed (any time)", f"{GA_HIST.best_ever()['fitness']:.4f}", f"{BO_BEST['target']:.4f}")]
print(f"{'':42s}{'GA':>12s}{'BO':>12s}")
for name, g, b in rows:
    print(f"{name:42s}{str(g):>12s}{str(b):>12s}")
COMPARISON = rows
""")

code(r"""
def distinct_curve(seq):
    seen, best, out = set(), -np.inf, []
    for k, y in seq:
        if k in seen:
            continue
        seen.add(k); best = max(best, y); out.append(best)
    return np.array(out)

ga_seq = []
for g in GA_HIST.generations:
    for i, (B, a, f) in enumerate(zip(g["B"], g["act"], g["fitness"])):
        if g["gen"] == 0 or g["age"][i] == 0:
            ga_seq.append(((B, a), f))
bo_seq = [((s["B"], s["act"]), s["target"]) for s in BO_HIST.steps]
fig, ax = plt.subplots(figsize=(6.2, 3.3))
for seq, c, lab in [(ga_seq, COLORS[1], "GA"), (bo_seq, COLORS[0], "BO")]:
    cur = distinct_curve(seq); ax.plot(np.arange(1, len(cur) + 1), cur, color=c, label=lab, drawstyle="steps-post")
ax.axhline(M.max(), color=INK_2, ls=":", lw=1.2, label=f"grid optimum {M.max():.4f}")
ax.axhspan(M.max() - 2 * SD_MEAN, M.max(), color=GRAY, alpha=0.15, lw=0, label="within 2 SD of it")
ax.set(xlabel="distinct configurations trained", ylabel="best val F1 so far (3 seeds)", title="Real problem: best so far vs cost")
ax.legend(loc="lower right"); fig.tight_layout(); save_figure(fig, "p2_ga_vs_bo"); plt.show()
""")

md(r"""
<!-- result:comparison -->
**Pros and cons** (the numbers are in the table above and in B3).

| | Genetic Algorithm | Bayesian Optimization |
|---|---|---|
| Sample efficiency | low: needs many evaluations; selection pressure suffers from flat, noisy fitness (Part 1 T2, T10e) | high: a global surrogate uses every observation (B3) |
| Noise | sensitive: windowed roulette amplifies noise; non-elitist age-based selection can lose the best (Part 1 §6.1) | explicit noise model (B6), but only if configured; the package default assumes no noise |
| Overhead per step | negligible | GP fit $O(n^3)$ plus acquisition optimization, negligible here, grows with $n$ |
| Parallelism | natural: a generation is a batch | sequential by design (batch BO needs extensions) |
| Search space | any encoding (bits, categorical alleles); no smoothness assumption | needs a kernel; categorical and integer handling is "experimental" in the package; assumes smoothness in $\log_2 B$ |
| Hyperparameters of the method | many ($N$, $L$, $p_c$, $p_m$, scaling) | few ($\kappa$, noise model, initial design) |
| Robustness / failure modes | many evaluations, but it is hard to be badly misled | a wrong surrogate (length scale, noise) gives confident wrong proposals (B2) |
""")

# =====================================================================================
md(r"""
## 7. Non-standard plot: the surrogate's belief over time

For each activation (columns), the plot shows three surrogates (rows): BO's own GP after the 8 random points, BO's own GP at the end of the run, and, at the end, a GP with the noise SD **fixed at the measured value** (B7d). Each panel shows:
- the GP posterior mean ± 2σ over $\log_2 B$,
- the observations made so far (dots), with the next proposal marked as a star,
- the **ground-truth grid** (crosses), which the GP never saw.

It shows how BO's uncertainty collapses where it samples, how its belief converges to the true landscape, and where the noise lets it be wrong.
""")

code(r"""
def belief(steps):
    o, _ = bo.make_optimizer(lambda B, a: 0.0, seed=0, noise="white")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in steps:
            o.register({"log2_B": s["log2_B"], "activation": s["act"]}, s["target"])
        return {a: o.predict([{"log2_B": x, "activation": a} for x in xs], return_std=True) for a in ACTIVATIONS}

n_tot = len(BO_HIST.steps)
rows_spec = [(8, belief(BO_HIST.steps[:8]), "BO's GP after 8 calls"),
             (n_tot, belief(BO_HIST.steps), f"BO's GP after {n_tot} calls\n(noise fitted -> 0)"),
             (n_tot, kn_post, f"{n_tot} calls, noise\nfixed at SD {SD_MEAN:.4f}")]
fig, axes = plt.subplots(3, 3, figsize=(12, 7.5), sharex=True, sharey=True)
for r, (k, bel, lab) in enumerate(rows_spec):
    nxt = BO_HIST.steps[k] if k < n_tot else None
    for c, a in enumerate(ACTIVATIONS):
        ax = axes[r, c]; mu, sd = bel[a]
        ax.fill_between(xs, mu - 2 * sd, mu + 2 * sd, color=ACT_COLORS[a], alpha=0.18, lw=0)
        ax.plot(xs, mu, color=ACT_COLORS[a], lw=1.8)
        ax.plot(np.log2(GRID_B), M[ACTIVATIONS.index(a)], "x", color=INK_2, ms=6, mew=1.5)
        obs = [s for s in BO_HIST.steps[:k] if s["act"] == a]
        ax.plot([s["log2_B"] for s in obs], [s["target"] for s in obs], "o", color=ACT_COLORS[a], mec="white", ms=6)
        if nxt is not None and nxt["act"] == a:
            ax.plot(nxt["log2_B"], nxt["target"], "*", color="black", ms=13)
        if r == 0: ax.set_title(a)
        if c == 0: ax.set_ylabel(f"{lab}\nval F1", fontsize=9)
        if r == 2: ax.set_xlabel("log2 B")
        ax.set_ylim(M.min() - 0.01, M.max() + 0.008)
fig.legend(handles=[Line2D([], [], color=GRAY, lw=6, alpha=0.4, label="GP mean ± 2σ"),
                    Line2D([], [], marker="o", ls="", color=GRAY, label="observed by BO"),
                    Line2D([], [], marker="*", ls="", color="black", ms=11, label="next proposal"),
                    Line2D([], [], marker="x", ls="", color=INK_2, label="ground-truth grid (unseen)")],
           loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.04, 1, 1)); save_figure(fig, "p2_belief"); plt.show()
""")

md(r"""
<!-- result:belief -->
**Reading the plot.**
- **Row 1.** After the random design, the bands are wide, and UCB proposes where mean plus uncertainty is largest. Here that is the ReLU boundary at $B = 16$, which is the true optimum.
- **Row 2.** By the end, BO's own GP has fitted the noise level to its lower bound (B6). It *interpolates* every observation: the bands pinch to zero at each dot, and the mean wiggles between them with a short length scale. The selection is still right (ReLU, small $B$), but the surrogate's confidence is overstated.
- **Row 3.** The same data with the noise fixed at the value measured in Part 1 gives a smooth posterior. It tracks the unseen ground-truth crosses to within about the noise level and ranks ReLU first at every $B$, as the grid does. Its maximum is lower than the best observation: the winner's curse, quantified in B7d.
""")

# =====================================================================================
md(r"""
## 8. Edge cases

| Edge case | Handling | Checked in |
|---|---|---|
| Continuous suggestion, integer $B$ | $B = \text{round}(2^x)$, clipped to [16, 1024]; every integer reachable | B1a, B1d |
| Categorical activation in a GP | package one-hot + kernel transform (relaxed one-hot → argmax) | B1c |
| Shared length scale for $\log_2 B$ and the one-hot dimensions | documented modelling assumption; calibration checked | B1, B2 |
| Repeated proposals (rounding, exploitation) | `allow_duplicate_points=True`; free cache hits; cost counted in distinct configurations | B9, §6 |
| Noisy objective, default GP assumes none | fitted `WhiteKernel`; tested where the truth is known | B2, B6 |
| Noise level not identifiable from few points | reported (fitted noise at its bound on the grid) | B2 |
| Optimum at a boundary | UCB probes the boundaries; edge optima found; flat landscape covered to the edges | B3c, B5b |
| Winner's curse: the best *observed* point is optimistic under noise | 3-seed fitness; compared with the GP posterior-mean maximiser | B7d |
| GP fitting warnings (length scale at its bound) | recorded with the run instead of being hidden | §4 |
| Test set leakage | access counter (once, after tuning) | F1 |
| Final model caught in a transient SGD spike | last 3 epochs must be on a plateau | F3 |
| Fair comparison with the GA | same objective, cache, number of calls; cost in distinct trainings | §6 |
""")

md("## 9. Summary of all checks")
code("summary()")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                               "language_info": {"name": "python"}})
nbf.write(nb, OUT)
print("wrote", OUT, len(cells), "cells")
