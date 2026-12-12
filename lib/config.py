"""Configuration dataclasses, component registries, overrides for sweeps.

A component (features, policy, init sampler, learner) is described by a
ComponentSpec(name, params). Registries map names to classes. Nested specs inside
`params` (e.g. a policy's `base`) are built recursively with the same registry.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

import numpy as np

from env import InitSampler, make_rngs, model_step
from defaults import (
    DEFAULT_T,
    DEFAULT_M,
    DEFAULT_N_ITER,
    DEFAULT_SELECTOR,
    EPISODE_SIZE,
    EVAL_HORIZON,
    EVAL_N_MC,
    EVAL_N_POINTS,
    EVAL_SEED,
)


# ----------------------------------------------------------------------------
# Specs and registries
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class ComponentSpec:
    """name: registry key; params: constructor kwargs (may contain nested ComponentSpec)."""

    name: str
    params: Dict[str, Any] = field(default_factory=dict)


class Registry:
    """name -> class. Use as decorator: @REG.register("name")."""

    def __init__(self, kind: str):
        self.kind, self._items = kind, {}

    def register(self, name: str) -> Callable:
        def deco(cls):
            self._items[name] = cls
            return cls

        return deco

    def build(self, spec: ComponentSpec, **extra):
        """Instantiate spec.name(**params, **extra); nested specs are built first."""
        if spec.name not in self._items:
            raise KeyError(
                f"unknown {self.kind} '{spec.name}'; known: {sorted(self._items)}"
            )
        params = {
            k: self.build(v) if isinstance(v, ComponentSpec) else v
            for k, v in spec.params.items()
        }
        return self._items[spec.name](**params, **extra)


FEATURES = Registry("features")
POLICIES = Registry("policy")
INITS = Registry("init sampler")
LEARNERS = Registry("learner")
STEPSIZES = Registry("stepsize")


# ----------------------------------------------------------------------------
# Experiment configuration
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class EnvConfig:
    noise_scale: float = 1.0  # 0 = deterministic, > 1 noisier (multiplies D)


# in ExperimentConfig:
@dataclass(frozen=True)
class DataConfig:
    T: int = DEFAULT_T  # steps per chain
    M: int = DEFAULT_M  # parallel chains
    restart_every: int = EPISODE_SIZE  # re-draw initial states every k steps
    double_sample: bool = False
    record_logb: bool = False


@dataclass(frozen=True)
class EvalConfig:
    n_points: int = EVAL_N_POINTS
    n_mc: int = EVAL_N_MC
    horizon: int = EVAL_HORIZON  # truncation bias ~ RHO**horizon * (typical cost scale)
    seed: int = EVAL_SEED  # fixed test set + fixed MC noise, independent of cfg.seed


@dataclass(frozen=True)
class PIConfig:
    n_iter: int = DEFAULT_N_ITER
    data: str = "fixed"  # "fixed": collect once; "fresh": collect at every iteration
    next_action: str = (
        "greedy"  # "greedy": evaluate the greedy policy; "behavior": use traj.Un
    )
    warm_start: bool = True  # pass the previous theta as theta0 to the learner
    start_from_target: bool = True  # iteration 1 evaluates cfg.target
    first_behavior: Optional[ComponentSpec] = None
    selector: str = DEFAULT_SELECTOR
    selector_kwargs: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    seed: int
    features: ComponentSpec
    behavior: ComponentSpec
    init: ComponentSpec
    learner: ComponentSpec
    stepsize: ComponentSpec = field(
        default_factory=lambda: ComponentSpec("constant", {"alpha": 1e-2})
    )
    target: ComponentSpec = field(default_factory=lambda: ComponentSpec("lqr"))
    # ExperimentConfig, after `target`:
    eval_init: ComponentSpec = field(
        default_factory=lambda: ComponentSpec("stratified", {})
    )
    # start states for Monte Carlo evaluation (cfg.init is only for data collection)
    compare: Optional[ComponentSpec] = None
    # optional policy to compare with (paired delta); memoryless, must not need a Q estimate

    data: DataConfig = field(default_factory=DataConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    env: EnvConfig = EnvConfig()
    pi: PIConfig = field(default_factory=PIConfig)


def config_hash(cfg: ExperimentConfig, length: int = 10) -> str:
    """Stable short hash of the full config (including the seed), for result file names."""
    s = json.dumps(dataclasses.asdict(cfg), sort_keys=True, default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:length]


# ----------------------------------------------------------------------------
# Overrides and sweeps
# ----------------------------------------------------------------------------
def _set(obj, path: Tuple[str, ...], value):
    key, rest = path[0], path[1:]
    if isinstance(obj, dict):
        new = dict(obj)
        new[key] = value if not rest else _set(obj[key], rest, value)
        return new
    new = value if not rest else _set(getattr(obj, key), rest, value)
    return dataclasses.replace(obj, **{key: new})


def override(cfg: ExperimentConfig, **changes) -> ExperimentConfig:
    """Return a copy of cfg with dotted-path changes (cfg is never mutated).

    Use a dict of changes if the path has dots:
        override(cfg, **{"data.T": 5000, "behavior.params.sigma": 100.0, "seed": 3})
    """
    for path, value in changes.items():
        cfg = _set(cfg, tuple(path.split(".")), value)
    return cfg


def sweep(
    base: ExperimentConfig, grid: Dict[str, list], seeds=(0,)
) -> Iterator[ExperimentConfig]:
    """Cartesian product of grid values x seeds.
    grid: {"dotted.path": [values...]}. Yields one config per combination, with
    its name suffixed by the swept values."""
    keys = list(grid)
    for combo in itertools.product(*(grid[k] for k in keys)):
        for seed in seeds:
            tag = "_".join(f"{k.split('.')[-1]}={v}" for k, v in zip(keys, combo))
            yield override(
                base, **dict(zip(keys, combo)), seed=seed, name=f"{base.name}[{tag}]"
            )


# ----------------------------------------------------------------------------
# Building runtime objects
# ----------------------------------------------------------------------------
@dataclass
class Components:
    phi: Any
    behavior: Any
    init: InitSampler
    rngs: Dict[str, np.random.Generator]
    stepsize: Any  # StepSize
    step: Any
    eval_init: InitSampler


def build_components(cfg):
    return Components(
        phi=FEATURES.build(cfg.features),
        behavior=POLICIES.build(cfg.behavior),
        step=partial(model_step, noise_scale=cfg.env.noise_scale),
        init=INITS.build(cfg.init),
        rngs=make_rngs(cfg.seed),
        stepsize=STEPSIZES.build(cfg.stepsize),
        eval_init=INITS.build(cfg.eval_init),
    )


def build_learner(cfg, comp):
    """Learner from cfg.learner. phi is always injected; the step-size schedule only
    for learners that declare `uses_stepsize = True` (TD, Q-learning)."""
    cls = LEARNERS._items[cfg.learner.name]
    extra = {"phi": comp.phi}
    if getattr(cls, "uses_stepsize", False):
        extra["stepsize"] = comp.stepsize
    return LEARNERS.build(cfg.learner, **extra)
