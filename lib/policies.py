"""Policy interface, plus action selectors (argmin_u Q(x, u) over the feasible set).

Convention: a policy maps states to FEASIBLE inputs.
    policy(X, rng): X (..., 3) -> U (...)     (output already passed through clip_u)
Concrete exploration policies live in policies_examples.py.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Optional

import numpy as np
from config import POLICIES
from defaults import (
    CURVATURE_TOL,
    DEFAULT_CORR,
    DEFAULT_EPS,
    DEFAULT_GRID_K,
    DEFAULT_SELECTOR,
)
from env import F, G, GAMMA, Q_MAX, RHO, STATE_DIM, clip_u

QFn = Callable[[np.ndarray, np.ndarray], np.ndarray]  # (X (...,3), U (...)) -> (...)


class Policy(ABC):
    """Base class for behavior / target policies.

    Subclasses implement `propose` (unclipped). `act` clips to feasibility, so a
    subclass can never return an infeasible input.
    """

    def reset(self, M: int, rng: np.random.Generator) -> None:
        """Called at the start of a rollout of M parallel chains (and at restarts).
        Stateful policies (e.g. correlated noise) re-initialize their (M,)-shaped state.
        """

    def bind(self, q_fn: QFn) -> None:
        """Give the policy the current Q estimate (needed by greedy-based policies).
        Wrappers should forward this to their base policy. Default: no-op."""

    @abstractmethod
    def propose(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Unclipped action. X: (..., 3) -> (...)."""

    def act(self, X, rng):
        """Feasible action. X: (..., 3) -> (...)."""
        X = np.asarray(X)
        return clip_u(X, self.propose(X, rng))

    __call__ = act

    def log_prob(self, X, U) -> np.ndarray:
        """log density of U given X under this policy, shape (...). Only needed
        for importance weights; raise if undefined (e.g. clipped policies have
        point masses at the bounds)."""
        raise NotImplementedError(f"{type(self).__name__} has no log_prob")


class Explore(Policy):
    """Exploration around any base policy (used by PolicyImprover, not registered in POLICIES).

    With probability eps the action is replaced by a uniform feasible one (u in [-q, Q_MAX - q]); then
    Gaussian noise of std `noise` (units of u) is added; Policy.act clips to feasibility.
    Only act / bind / reset of the base are used, so any base policy works (LQR, greedy bound to a Q...).

    Args: base: Policy, eps in [0, 1], noise >= 0.
    """

    def __init__(self, base, eps: float = 0.0, noise: float = 0.0):
        self.base, self.eps, self.noise = base, eps, noise

    def bind(self, q_fn):
        self.base.bind(q_fn)

    def reset(self, M, rng):
        self.base.reset(M, rng)

    def propose(self, X, rng):
        U = self.base.act(X, rng)  # (...)  already feasible
        if self.noise > 0:
            U = U + self.noise * rng.standard_normal(U.shape)
        if self.eps > 0:
            lo = -np.asarray(X)[..., 0]
            rand = rng.uniform(lo, lo + Q_MAX)
            U = np.where(rng.random(U.shape) < self.eps, rand, U)
        return U


# ----------------------------------------------------------------------------
# Action selectors: u* = argmin_{u in [-q, Q_MAX - q]} Q(x, u)
# ----------------------------------------------------------------------------
class ActionSelector(ABC):
    @abstractmethod
    def select(self, q_fn: QFn, X: np.ndarray) -> np.ndarray:
        """X: (..., 3) -> greedy feasible u, shape (...)."""


class QuadraticInUSelector(ActionSelector):
    """Exact minimizer for any Q that is quadratic in u (e.g. linear/quadratic features).

    Evaluates Q at 3 points of the feasible interval (s = 0, 1/2, 1 with
    u = lo + s (hi - lo)), fits Q(s) = A s^2 + B s + C, and returns the best of
        - both endpoints (s = 0, 1), always candidates
        - the vertex s* = -B / (2A), clipped to [0, 1], only if A > 0 (convex)
    Cost: 5 evaluations of Q per state.
    """

    def select(self, q_fn, X):
        X = np.asarray(X)
        lo, hi = -X[..., 0], Q_MAX - X[..., 0]
        width = hi - lo  # = Q_MAX
        f = [q_fn(X, lo + s * width) for s in (0.0, 0.5, 1.0)]  # each (...)
        A = 2 * f[0] - 4 * f[1] + 2 * f[2]
        B = f[2] - f[0] - A
        s_star = np.where(
            A > CURVATURE_TOL, -B / (2 * np.where(A > CURVATURE_TOL, A, 1.0)), 0.0
        )
        s_star = np.clip(s_star, 0.0, 1.0)
        cands = np.stack(
            [np.zeros_like(s_star), np.ones_like(s_star), s_star], axis=-1
        )  # (..., 3)
        U = lo[..., None] + cands * width[..., None]  # (..., 3)
        vals = q_fn(X[..., None, :], U)  # (..., 3)
        best = np.argmin(vals, axis=-1)
        return np.take_along_axis(U, best[..., None], axis=-1)[..., 0]


class GridSelector(ActionSelector):
    """Generic selector: argmin over K evenly spaced feasible points (endpoints included).
    Works for any Q (non-quadratic in u); error ~ grid spacing Q_MAX / (K - 1).

    Args: K (int): number of grid points.
    """

    def __init__(self, K: int = DEFAULT_GRID_K):
        self.s = np.linspace(0.0, 1.0, K)  # (K,)

    def select(self, q_fn, X):
        X = np.asarray(X)
        lo = -X[..., 0]
        U = lo[..., None] + self.s * Q_MAX  # (..., K)
        vals = q_fn(X[..., None, :], U)  # (..., K)
        return np.take_along_axis(U, np.argmin(vals, -1)[..., None], -1)[..., 0]


SELECTORS = {"quadratic_in_u": QuadraticInUSelector, "grid": GridSelector}


def make_selector(name: str, **kwargs) -> ActionSelector:
    return SELECTORS[name](**kwargs)


@POLICIES.register("uniform")
class UniformFeasible(Policy):
    """u ~ Uniform over the whole feasible interval [-q, Q_MAX - q] (width Q_MAX).
    Maximal exploration, state-independent density -> log_prob = -log(Q_MAX)."""

    def propose(self, X, rng):
        lo = -X[..., 0]
        return rng.uniform(lo, lo + Q_MAX)  # (...)

    def log_prob(self, X, U):
        return np.full(np.shape(U), -np.log(Q_MAX))


@POLICIES.register("constant")
class Constant(Policy):
    """u = value (clipped to feasibility)."""

    def __init__(self, value: float = 0.0):
        self.value = value

    def propose(self, X, rng):
        return np.full(X.shape[:-1], self.value)


@POLICIES.register("greedy")
class GreedyPolicy(Policy):
    """u = argmin_u Q(x, u) for the bound Q estimate (see Policy.bind).

    Args: selector ("quadratic_in_u" | "grid"), selector_kwargs (e.g. {"K": 201}).
    Raises if used before `bind`.
    """

    def __init__(
        self, selector: str = DEFAULT_SELECTOR, selector_kwargs: Optional[dict] = None
    ):
        self.selector = make_selector(selector, **(selector_kwargs or {}))
        self.q_fn: Optional[QFn] = None

    def bind(self, q_fn):
        self.q_fn = q_fn

    def propose(self, X, rng):
        if self.q_fn is None:
            raise RuntimeError("GreedyPolicy.bind(q_fn) must be called first")
        return self.selector.select(self.q_fn, X)


@POLICIES.register("gaussian_around")
class GaussianAround(Policy):
    """u = base(x) + sigma * N(0, 1), then clipped (so there are point masses at the bounds).

    Args: base (Policy; typically greedy), sigma (float, absolute units of u).
    """

    def __init__(self, base: Policy, sigma: float):
        self.base, self.sigma = base, sigma

    def reset(self, M, rng):
        self.base.reset(M, rng)

    def bind(self, q_fn):
        self.base.bind(q_fn)

    def propose(self, X, rng):
        return self.base.act(X, rng) + self.sigma * rng.standard_normal(X.shape[:-1])


@POLICIES.register("epsilon")
class EpsilonMix(Policy):
    """With probability eps take `other` (default: uniform feasible), else `base`.
    Per-sample coin flip. Args: base (Policy), eps in [0, 1], other (Policy)."""

    def __init__(
        self, base: Policy, eps: float = DEFAULT_EPS, other: Optional[Policy] = None
    ):
        self.base, self.eps = base, eps
        self.other = other if other is not None else UniformFeasible()

    def reset(self, M, rng):
        self.base.reset(M, rng)
        self.other.reset(M, rng)

    def bind(self, q_fn):
        self.base.bind(q_fn)
        self.other.bind(q_fn)

    def propose(self, X, rng):
        coin = rng.random(X.shape[:-1]) < self.eps  # (...)
        return np.where(coin, self.other.act(X, rng), self.base.act(X, rng))


@POLICIES.register("correlated_noise")
class CorrelatedNoise(Policy):
    """u = base(x) + n_t, with n an AR(1) (discrete OU) process per chain, stationary std sigma:
        n+ = corr * n + sigma * sqrt(1 - corr^2) * N(0, 1).
    corr = 0 gives white noise, corr -> 1 gives slowly varying (sticky) exploration.
    Stateful: n has shape (M,), so X must have leading shape (M,). Call reset(M, rng) first.

    Args: base (Policy), sigma (float), corr (float in [0, 1)).
    """

    def __init__(self, base: Policy, sigma: float, corr: float = DEFAULT_CORR):
        self.base, self.sigma, self.corr = base, sigma, corr
        self.n: Optional[np.ndarray] = None

    def reset(self, M, rng):
        self.base.reset(M, rng)
        self.n = self.sigma * rng.standard_normal(M)  # (M,) stationary draw

    def bind(self, q_fn):
        self.base.bind(q_fn)

    def propose(self, X, rng):
        assert (
            self.n is not None and X.shape[0] == self.n.shape[0]
        ), "call reset(M, rng) with matching M"
        c = self.corr
        self.n = c * self.n + self.sigma * np.sqrt(1 - c**2) * rng.standard_normal(
            self.n.shape
        )
        return self.base.act(X, rng) + self.n
