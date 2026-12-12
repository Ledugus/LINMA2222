"""Example configs (schema 2): the general part is shared, `pe=` holds the policy-evaluation settings and
`pi=` the policy-iteration ones. Build new configs from these with override(), e.g.
    override(BASELINE, name="x", **{"pi.explore.eps": 0.4, "pe.eval.n_mc": 500, "env.noise_scale": 0.0})
"""

from config import (
    EPISODE_SIZE,
    INITS,
    ComponentSpec,
    DataConfig,
    ExperimentConfig,
    ExploreConfig,
    PEConfig,
    PIConfig,
    override,
)
from env import FixedInit, UniformInit, StratifiedInit
from defaults import Q_MAX

INITS.register("uniform")(UniformInit)
INITS.register("fixed")(FixedInit)
INITS.register("stratified")(StratifiedInit)

# Linear + quadratic features, LSTD. Policy evaluation: LQR evaluated from uniform-random data.
# Policy iteration: starts from the LQR (the baseline, row 0), epsilon-greedy exploration around the
# current policy, new data at every iteration, bootstrap with the current greedy policy (off-policy).
BASELINE = ExperimentConfig(
    name="baseline",
    seed=0,
    features=ComponentSpec("linear+quadratic"),
    init=ComponentSpec("uniform", {"q_range": (0.0, Q_MAX), "za": "stationary"}),
    learner=ComponentSpec("lstd", {"reg": 1e-8}),
    stepsize=ComponentSpec("constant", {"alpha": 1e-2}),
    data=DataConfig(T=20000, M=1, restart_every=EPISODE_SIZE),
    pe=PEConfig(behavior=ComponentSpec("uniform")),
    pi=PIConfig(n_iter=10, data_mode="fresh", next_action="greedy"),
)

# TD(0): fine off-policy, so the same setup as BASELINE.
TD0 = override(BASELINE, name="td0", learner=ComponentSpec("td_lambda", {"lam": 0.0}))

# TD(0.8) is only consistent on-policy: evaluate the behavior itself (PE) / the exploring policy (PI),
# with small exploration that decreases over the iterations.
TD8 = override(
    BASELINE,
    name="td08",
    learner=ComponentSpec("td_lambda", {"lam": 0.8}),
    **{
        "pe.mode": "behavior",
        "pi.next_action": "behavior",
        "pi.explore": ExploreConfig("epsilon", eps=0.1, schedule="decreasing"),
    },
)

# BRM: single next-state sample (biased) and the double-sampling version (unbiased).
BRM = override(BASELINE, name="brm", learner=ComponentSpec("brm", {"W": 1e-6}))
BRM_DOUBLE = override(BRM, name="brm_double", **{"data.double_sample": True})

QL = override(
    BASELINE,
    name="qlearning",
    learner=ComponentSpec("q_lambda", {"lam": 0.0}),
    stepsize=ComponentSpec("inverse_time", {"alpha0": 1e-2, "k0": 5000.0}),
)

# Linear-only features: tests what a misspecified (too small) class can learn.
LINEAR = override(BASELINE, name="linear", **{"features.name": "linear"})

# Gaussian noise around the current greedy policy (std in units of u).
GREEDY_NOISY = override(
    BASELINE,
    name="greedy_noisy",
    **{"pi.explore": ExploreConfig("gaussian", sigma=50.0)},
)

# Sticky (autocorrelated) noise: only available for policy evaluation, around a Q-free base (LQR).
# The iteration behavior has no sticky option (the exploration block is epsilon / gaussian / greedy).
LQR_STICKY = override(
    BASELINE,
    name="lqr_sticky",
    **{
        "pe.behavior": ComponentSpec(
            "correlated_noise",
            {"base": ComponentSpec("lqr"), "sigma": 50.0, "corr": 0.9},
        )
    },
)

# Environment: deterministic (noise_scale 0: BRM single = double = LSTD) and 3x noisier.
DETERMINISTIC = override(BASELINE, name="deterministic", **{"env.noise_scale": 0.0})
NOISY = override(BASELINE, name="noisy", **{"env.noise_scale": 3.0})
