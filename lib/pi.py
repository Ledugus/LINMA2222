"""Generic approximate policy iteration around any learner with the common interface.

    repeat n_iter times:
        bind behavior to the current Q          (greedy-based behaviors use it)
        data   <- collect_fn(behavior)           (once if data == "fixed", else every iteration)
        next_U <- selector(Xn)  ("greedy")  or  traj.Un  ("behavior")
        next_U2 <- selector(Xn2) or traj.Un2     (only if the data holds a second next state, see below)
        theta  <- learner.fit(data, next_U, theta_prev if warm_start[, next_U2=next_U2])
Policy improvement = greedy with respect to the new theta (via ActionSelector).
Using QLambda in this loop is allowed (it ignores next_U); n_iter = 1 is plain Q-learning.

Double sampling: if the data was collected with cfg.data.double_sample = True, every (x, u) has a second,
independent next state Xn2 (and Un2, the behavior's action there). The bootstrap action for it is chosen
exactly like the one for Xn (same next_action rule) and handed to the learner as `next_U2`.
A learner opts in by setting the class attribute `uses_double_sample = True` and accepting
`fit(traj, next_U, theta0, next_U2=None)`; other learners keep receiving the original call and
simply ignore the second sample.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from data import Trajectories, collect
from policies import Policy, GreedyPolicy


@dataclass
class PIResult:
    """thetas: (n_iter + 1, d), row 0 = theta0. history: one dict per iteration
    (whatever `callback` returned)."""

    thetas: np.ndarray
    history: List[Dict[str, Any]] = field(default_factory=list)


def make_collect_fn(cfg, comp) -> Callable[[Policy], Trajectories]:
    """Data acquisition closure from cfg.data: behavior -> Trajectories. Successive calls
    keep consuming the same rng streams, so the whole PI run is reproducible.
    cfg.data.double_sample makes the closure also record a second next state per transition.
    """
    d = cfg.data
    return lambda behavior: collect(
        behavior,
        d.T,
        d.M,
        comp.init,
        comp.rngs,
        comp.step,
        d.restart_every,
        d.record_logb,
        d.double_sample,
    )


class PolicyImprover:
    """... (docstring as before) plus:
    initial_policy: Q-free, memoryless Policy (e.g. LQR). If given, iteration 1 EVALUATES it
        (bootstrap with initial_policy(x'), and (x'') if double) instead of greedy(theta0);
        thetas[1] = Q^{initial_policy}, then iterations 2.. improve it greedily.
    initial_behavior: Q-free exploratory Policy used to collect the iteration-1 data
        (e.g. epsilon around the LQR). If None, initial_policy itself is used: no exploration,
        so u is a function of x and Q(x, u) is not identifiable in u.
    rngs: dict with "explore" and "explore2" Generators (comp.rngs); used to call
        initial_policy.act (ignored by a deterministic policy such as the LQR).
    """

    def __init__(
        self,
        phi,
        learner,
        behavior: Policy,
        collect_fn,
        pi_cfg,
        theta0: Optional[np.ndarray] = None,
        callback=None,
        initial_policy: Optional[Policy] = None,
        initial_behavior: Optional[Policy] = None,
        rngs: Optional[dict] = None,
    ):
        self.phi, self.learner, self.behavior = phi, learner, behavior
        self.collect_fn, self.cfg, self.callback = collect_fn, pi_cfg, callback
        self.theta0 = np.zeros(phi.dim) if theta0 is None else np.asarray(theta0, float)
        self._greedy = GreedyPolicy(pi_cfg.selector, dict(pi_cfg.selector_kwargs))
        self.selector = self._greedy.selector
        self._warned_double = False
        self.initial_policy = initial_policy
        self.initial_behavior = (
            initial_behavior if initial_behavior is not None else initial_policy
        )
        self.rngs = rngs
        if initial_policy is not None and rngs is None:
            raise ValueError("initial_policy needs rngs (comp.rngs) to call act()")

    def greedy_policy(self, theta: np.ndarray) -> GreedyPolicy:
        g = GreedyPolicy(self.cfg.selector, dict(self.cfg.selector_kwargs))
        g.bind(self.phi.q_fn(theta))
        return g

    def policy(self, i: int, theta: np.ndarray) -> Policy:
        """Policy 'at iteration i' for evaluation: i = 0 -> initial_policy (the baseline) if
        given, else greedy(theta_i). Use this for row 0 of the performance curves."""
        if i == 0 and self.initial_policy is not None:
            return self.initial_policy
        return self.greedy_policy(theta)

    def _bootstrap_actions(self, q_fn, X, Un):
        if self.cfg.next_action == "greedy":
            return self.selector.select(q_fn, X)
        if self.cfg.next_action == "behavior":
            return Un
        raise ValueError(f"unknown next_action '{self.cfg.next_action}'")

    @staticmethod
    def _act(policy: Policy, X: np.ndarray, rng) -> np.ndarray:
        """policy.act on (T, M, 3) states -> (T, M)."""
        return policy.act(X.reshape(-1, X.shape[-1]), rng).reshape(X.shape[:-1])

    def run(self) -> PIResult:
        cfg, theta = self.cfg, self.theta0.copy()
        thetas, history, traj = [theta.copy()], [], None
        for i in range(1, cfg.n_iter + 1):
            q_fn = self.phi.q_fn(theta)
            first = i == 1 and self.initial_policy is not None  # evaluate the baseline

            if traj is None or cfg.data == "fresh":
                if first:
                    beh = self.initial_behavior  # Q-free: nothing to bind
                else:
                    beh = self.behavior
                    beh.bind(q_fn)
                traj = self.collect_fn(beh)

            # bootstrap actions: baseline policy at iteration 1, else the usual rule
            if first:
                next_U = self._act(self.initial_policy, traj.Xn, self.rngs["explore"])
            else:
                next_U = self._bootstrap_actions(q_fn, traj.Xn, traj.Un)  # (T, M)

            kwargs = {}
            if traj.double:
                if getattr(self.learner, "uses_double_sample", False):
                    if first:
                        kwargs["next_U2"] = self._act(
                            self.initial_policy, traj.Xn2, self.rngs["explore2"]
                        )
                    else:
                        kwargs["next_U2"] = self._bootstrap_actions(
                            q_fn, traj.Xn2, traj.Un2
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
