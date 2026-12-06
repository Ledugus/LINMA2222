# RL experiments on a constrained control problem

Learn and evaluate Q-functions (LSTD, BRM, TD(λ), Watkins Q(λ)) with linear features on a small stochastic control problem, run policy iteration around them, and judge every policy by Monte Carlo.
Everything is driven by a **config**; you can use it through a UI, a command line, or Python.

## **Convention:** 
algorithms and learned parameters work in *cost*. Everything displayed or returned (tables, plots, API) is a **reward** = −cost. Higher is better.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # needs Python 3.10+
```

| Way | Command |
|---|---|
| UI | `streamlit run app.py` |
| Command line | `python run_config.py BASELINE --experiment iteration --out results/my_run` |
| Python | see below |

```python
import sys; sys.path.insert(0, "lib")                  # from the repository root
import api

cfg = api.load_config("BASELINE")                      # built-in name, saved name, .json path, or dict
cfg = api.override(cfg, **{"eval.n_mc": 500, "data.T": 5000})

res = api.run(cfg, "evaluation")                       # or "iteration" for policy iteration
res.summary()                                          # dict: J, clip rate, Q error, paired delta...
res.table()                                            # DataFrame, one row per start state
res.thetas()                                           # learned parameters, one column per feature
res.save_figures("figures/my_run")                     # PNG files
res.save("results/my_run")                             # config, tables, summary, figures

df = api.summarize(api.run_sweep("BASELINE", {"data.T": [2000, 20000]}, seeds=range(5)))
```

In the UI, every plot has a **Save as PNG** button. Configs are edited with one input per parameter and
can be saved to / loaded from `configs/`.

## The two experiments

| | What it does | Judged by |
|---|---|---|
| `evaluation` | Collect data with the *behavior* policy, fit the learner once, compare its Q with Monte Carlo for a *target* policy (default: LQR) | Q error vs Monte Carlo (and `J` of the target policy as a baseline) |
| `iteration` | Policy iteration: fit Q, take the greedy policy, repeat; then evaluate each iterate by Monte Carlo | `J` per iteration, clip rate, paired Δ vs a reference policy, trajectories |

## What the numbers mean

- **Q(x, u)**: value of taking `u` now, then following the policy. This is what the learner estimates.
- **V(x) = Q(x, π(x))**: value of a start state when the policy chooses the first input as well (Monte Carlo only).
- **J = Σ w_p V(x_p)**: the *one number per policy*: weighted mean of V over the start states.
  The weights make it an estimate of the average under *uniform q × stationary za*, although the stratified
  start states over-represent the edges of `[0, Q_MAX]`. Turn the sampler's `weighted` option off for a plain mean.
- **Clip rate**: share of decisions where `u` lands on a bound of `[-q, Q_MAX - q]`.
- **Paired Δ**: `V_policy − V_reference` computed with the *same noise*, so it is far less noisy than comparing two `J`.
  `ΔJ > 0`: the policy is better. "Start states won" is the weighted share where Δ > 0.
- `± se` always means Monte Carlo standard error only (not the variation from choosing other start states).

## Config

A config has these parts (each component is `name` + `params`; the UI builds the inputs from the constructors):

| Field | Meaning |
|---|---|
| `features`, `learner`, `stepsize` | Q approximation, learning algorithm, step-size schedule (TD / Q(λ) only) |
| `pi` | Policy iteration: iterations, `fixed` or `fresh` data, bootstrap action `greedy` or `behavior`, selector |
| `init`, `data`, `behavior` | Start states and size of the training data; exploration policy |
| `target`, `compare` | Policy to evaluate (default `lqr`); optional policy for the paired comparison |
| `eval_init`, `eval` | Start states of the Monte Carlo evaluation (stratified by default); points, rollouts, horizon |
| `seed` | Training data seed. The evaluation uses its own fixed seed, so runs are comparable |

Edit through the UI, or load a `.json` and use `api.override(cfg, **{"learner.params.lam": 0.5})`.

## Repository layout

```
app.py              Streamlit UI
run_config.py       command line (also a minimal API example)
run_basic.py        quick script, plots a few configs
lib/
  api.py            run / load / save / sweep, Result object   <- entry point for scripts
  experiments.py    the two experiments (no UI)
  figures.py, plots.py   plot registry, matplotlib figures, PNG saving
  config.py, config_io.py, config_form.py, configs_examples.py   configs, json, UI form, built-in examples
  env.py, defaults.py    dynamics, cost, start-state samplers, global constants
  features.py, policies.py, stepsizes.py, learners.py   components (registered by name)
  lqr.py            LQR policy and the threshold for its penalty
  data.py, mc_eval.py, pi.py   data collection, Monte Carlo evaluation, policy iteration
configs/            your saved configs   (git-ignored)
figures/, results/  generated output     (git-ignored)
```

## Add your own component

Register it by name and give every constructor parameter a default; it then shows up in the UI.

```python
from policies import POLICIES, Policy

@POLICIES.register("my_policy")
class MyPolicy(Policy):
    def __init__(self, gain: float = 0.1):
        self.gain = gain
    def propose(self, X, rng):                 # X: (..., 3) -> u: (...); clipping is done for you
        return -self.gain * X[..., 0]
```

Same pattern for `FEATURES`, `LEARNERS`, `STEPSIZES`, `INITS`. Shapes are documented in the docstrings.

## Gotchas

- **`evaluation` needs policies that don't need a Q estimate.** A `greedy` behavior, target or comparison policy
  (including as the `base` of `epsilon`) fails with "bind must be called first". Use `lqr` or `constant` as base.
  Greedy-based exploration is for `iteration`, where it is bound to the current Q (use `data = fresh`, since at
  iteration 1 the parameters are 0 and the greedy action is an arbitrary tie-break).
- **TD(λ) and Q(λ) need a single chain** (`data.M = 1`). λ > 0 in TD is only consistent with on-policy data.
- **At least 15 evaluation points** with the default stratification (5 `q` strata × 3 `za` strata).
- **The LQR policy needs a penalty above a threshold** (0.632 for the default constants); the default is 1.5 × threshold.
- **Cost of a run**: each Monte Carlo evaluation simulates `n_mc × n_points × horizon` steps, once per iterate.

## Reproducibility

Every random factor (start states, noise, exploration, evaluation) has its own stream spawned from the seed,
so changing one factor leaves the others unchanged, and two policies evaluated on the same `eval` settings
see identical noise.
