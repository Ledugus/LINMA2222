"""Example configs and init-sampler registration.

Usage:
    import features_examples, policies_examples, configs_examples
    from config import build_components, sweep
    from data import collect

    cfg = configs_examples.BASELINE
    comp = build_components(cfg)
    traj = collect(comp.behavior, cfg.data.T, cfg.data.M, comp.init, comp.rngs,
                   cfg.data.restart_every, cfg.data.record_logb)
    # traj.X (T, M, 3), traj.U (T, M), traj.W (T, M), ...

    for c in sweep(cfg, {"behavior.params.sigma": [10, 50, 200]}, seeds=range(5)):
        ...
"""

from config import (
    EPISODE_SIZE,
    INITS,
    ComponentSpec,
    DataConfig,
    EvalConfig,
    PIConfig,
    ExperimentConfig,
    override,
)
from env import FixedInit, UniformInit, StratifiedInit
from defaults import Q_MAX

INITS.register("uniform")(UniformInit)
INITS.register("fixed")(FixedInit)
INITS.register("stratified")(StratifiedInit)

# Quadratic features, uniform-random exploration, TD(lambda) learner (to be written).
BASELINE = ExperimentConfig(
    name="baseline",
    seed=0,
    features=ComponentSpec("linear+quadratic"),
    behavior=ComponentSpec("uniform"),
    init=ComponentSpec("uniform", {"q_range": (0.0, Q_MAX), "za": "stationary"}),
    learner=ComponentSpec("lstd", {"reg": 1e-8}),
    stepsize=ComponentSpec("constant", {"alpha": 1e-2}),
    data=DataConfig(T=20000, M=1, restart_every=EPISODE_SIZE),
    eval=EvalConfig(),
    pi=PIConfig(n_iter=10, data="fixed", next_action="greedy"),
)
TD0 = override(BASELINE, name="td0", learner=ComponentSpec("td_lambda", {"lam": 0.0}))
TD8 = override(
    BASELINE,
    name="td08",
    learner=ComponentSpec("td_lambda", {"lam": 0.8}),
    **{"pi.next_action": "behavior", "pi.data": "fresh"}
)  # on-policy for lam>0
BRM = override(BASELINE, name="brm", learner=ComponentSpec("brm", {"W": 1e-6}))
QL = override(
    BASELINE,
    name="qlearning",
    learner=ComponentSpec("q_lambda", {"lam": 0.0}),
    stepsize=ComponentSpec("inverse_time", {"alpha0": 1e-2, "k0": 5000.0}),
)

# Linear-only features: tests what a misspecified (too small) class can learn.
LINEAR = override(BASELINE, name="linear", **{"features.name": "linear"})

# Greedy + Gaussian noise (needs behavior.bind(q_fn) from the learner before collect()).
GREEDY_NOISY = override(
    BASELINE,
    name="greedy_noisy",
    behavior=ComponentSpec(
        "gaussian_around",
        {
            "base": ComponentSpec("greedy", {"selector": "quadratic_in_u"}),
            "sigma": 50.0,
        },
    ),
)

# Sticky (autocorrelated) noise around the greedy policy.
GREEDY_STICKY = override(
    BASELINE,
    name="greedy_sticky",
    behavior=ComponentSpec(
        "correlated_noise",
        {
            "base": ComponentSpec("greedy"),
            "sigma": 50.0,
            "corr": 0.9,
        },
    ),
)
