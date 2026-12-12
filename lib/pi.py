"""Generic approximate policy iteration around any learner with the common interface.

    pi_0 = cfg.first_policy (e.g. LQR)  or, without one, greedy(theta_0 = 0) (an arbitrary tie-break)
    repeat i = 1..n_iter:
        behavior_i = exploration(cfg.explore) around pi_{i-1}        (always the policy being evaluated)
        data       <- collect_fn(behavior_i)                          (once if data_mode == "fixed")
        next_U     <- pi_0(Xn) at i = 1 if there is a first policy (next_action "greedy"),
                      selector(Xn) ("greedy") or traj.Un ("behavior") otherwise
        next_U2    <- same rule at Xn2 / Un2                          (only if the data has a second next state)
        theta_i    <- learner.fit(data, next_U, theta_{i-1} if warm_start[, next_U2=next_U2])
        pi_i       =  greedy(theta_i)                                  (via the ActionSelector)
Row i of the results is pi_i; row 0 is pi_0. Using QLambda in this loop is allowed (it ignores next_U).

Exploration (cfg.explore = ExploreConfig): kind "greedy" (none), "epsilon" (uniform feasible action with
probability eps) or "gaussian" (noise of std sigma), the strength at iteration i is multiplied by
explore.scale(i) (constant or decreasing). The base is ALWAYS the policy of the previous iteration.

Double sampling: if the data was collected with cfg.data.double_sample = True, every (x, u) has a second,
independent next state Xn2 (and Un2). The bootstrap action there follows the same rule and is handed to
the learner as `next_U2` if it declares `uses_double_sample = True`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from data import Trajectories, collect
from policies import Policy, GreedyPolicy, Explore


@dataclass
class PIResult:
    """thetas: (n_iter + 1, d), row 0 = theta0. history: one dict per iteration
    (whatever `callback` returned)."""

    thetas: np.ndarray
    history: List[Dict[str, Any]] = field(default_factory=list)


def make_collect_fn(cfg, comp) -> Callable[[Policy], Trajectories]:
    """Data acquisition closure from cfg.data: behavior -> Trajectories. Successive calls keep consuming
    the same rng streams, so the whole PI run is reproducible. cfg.data.double_sample makes the closure
    also record a second next state per transition; comp.step is the (noise-scaled) dynamics.
    """
    d = cfg.data
    return lambda behavior: collect(
        behavior,
        d.T,
        d.M,
        comp.init,
        comp.rngs,
        d.restart_every,
        d.record_logb,
        d.double_sample,
        step=comp.step,
    )


class PolicyImprover:
    """Args:
    phi: FeatureMap. learner: Learner (see learners.py).
    collect_fn: behavior -> Trajectories (see make_collect_fn; any other acquisition method can be plugged in).
    pi_cfg: PIConfig (n_iter, data_mode, explore, next_action, warm_start, selector, selector_kwargs, ...).
    initial_policy: Q-free, memoryless Policy (e.g. LQR) or None. If given, it is pi_0: iteration 1
        evaluates it, thetas[1] = Q^{initial_policy}, then iterations 2.. improve it greedily.
    rngs: dict with "explore" and "explore2" Generators (comp.rngs); used to call initial_policy.act
        (ignored by a deterministic policy such as the LQR). Required with initial_policy.
    theta0: (d,) initial parameters (zeros if None).
    callback: callback(i, theta, improver) -> dict, called after each iteration with i = 1..n_iter
        (e.g. MC errors); results stored in PIResult.history.
    """

    def __init__(
        self,
        phi,
        learner,
        collect_fn,
        pi_cfg,
        initial_policy: Optional[Policy] = None,
        rngs: Optional[dict] = None,
        theta0: Optional[np.ndarray] = None,
        callback=None,
    ):
        self.phi, self.learner = phi, learner
        self.collect_fn, self.cfg, self.callback = collect_fn, pi_cfg, callback
        self.theta0 = np.zeros(phi.dim) if theta0 is None else np.asarray(theta0, float)
        self._greedy = GreedyPolicy(pi_cfg.selector, dict(pi_cfg.selector_kwargs))
        self.selector = self._greedy.selector
        self._warned_double = False
        self.initial_policy = initial_policy
        self.rngs = rngs
        if initial_policy is not None and rngs is None:
            raise ValueError("initial_policy needs rngs (comp.rngs) to call act()")

    # ------------------------------------------------------------------ policies
    def greedy_policy(self, theta: np.ndarray) -> GreedyPolicy:
        """Deterministic greedy policy for theta (what MC evaluation should evaluate)."""
        g = GreedyPolicy(self.cfg.selector, dict(self.cfg.selector_kwargs))
        g.bind(self.phi.q_fn(theta))
        return g

    def policy(self, i: int, theta: np.ndarray) -> Policy:
        """Policy of row i: initial_policy for i = 0 if given, else greedy(theta_i)."""
        if i == 0 and self.initial_policy is not None:
            return self.initial_policy
        return self.greedy_policy(theta)

    def behavior(self, i: int, theta: np.ndarray) -> Policy:
        """Behavior that collects the data of iteration i (theta = theta_{i-1}): the exploration of
        cfg.explore around pi_{i-1} = self.policy(i - 1, theta), scaled by explore.scale(i).
        """
        base, ex = self.policy(i - 1, theta), self.cfg.explore
        s = ex.scale(i)
        if ex.kind == "greedy":
            return base
        if ex.kind == "epsilon":
            return Explore(base, eps=ex.eps * s)
        if ex.kind == "gaussian":
            return Explore(base, noise=ex.sigma * s)
        raise ValueError(f"unknown explore kind '{ex.kind}'")

    # ------------------------------------------------------------------ bootstrap
    @staticmethod
    def _act(policy: Policy, X: np.ndarray, rng) -> np.ndarray:
        """policy.act on (T, M, 3) states -> (T, M)."""
        return policy.act(X.reshape(-1, X.shape[-1]), rng).reshape(X.shape[:-1])

    def _next_actions(self, i, q_fn, X, Un, stream):
        """Bootstrap action at the next states X (T, M, 3), Un (T, M): what the behavior did there.
        stream: "explore" (x') or "explore2" (x'')."""
        nxt = self.cfg.next_action
        if nxt == "greedy":
            if i == 1 and self.initial_policy is not None:  # evaluate pi_0 itself
                return self._act(self.initial_policy, X, self.rngs[stream])
            return self.selector.select(q_fn, X)  # greedy for the current Q
        if nxt == "behavior":
            return Un  # action actually taken by the (exploring) behavior
        raise ValueError(f"unknown next_action '{nxt}'")

    # ------------------------------------------------------------------ loop
    def run(self) -> PIResult:
        cfg, theta = self.cfg, self.theta0.copy()
        thetas, history, traj = [theta.copy()], [], None
        for i in range(1, cfg.n_iter + 1):
            q_fn = self.phi.q_fn(theta)  # Q of pi_{i-1} when i >= 2

            if traj is None or cfg.data_mode == "fresh":
                traj = self.collect_fn(
                    self.behavior(i, theta)
                )  # X (T,M,3), ... (+ Xn2, Un2, W2 if double)

            next_U = self._next_actions(i, q_fn, traj.Xn, traj.Un, "explore")  # (T, M)

            kwargs = {}
            if traj.double:
                if getattr(self.learner, "uses_double_sample", False):
                    kwargs["next_U2"] = self._next_actions(
                        i, q_fn, traj.Xn2, traj.Un2, "explore2"
                    )
                elif not self._warned_double:
                    warnings.warn(
                        f"data has a second next state but {type(self.learner).__name__} "
                        "does not use it (no `uses_double_sample`): it is ignored"
                    )
                    self._warned_double = True

            theta = self.learner.fit(
                traj, next_U, theta if cfg.warm_start else None, **kwargs
            )
            thetas.append(theta.copy())
            if self.callback is not None:
                history.append(self.callback(i, theta, self))
        return PIResult(np.stack(thetas), history)
