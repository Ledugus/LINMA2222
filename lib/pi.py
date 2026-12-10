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
        d.restart_every,
        d.record_logb,
        d.double_sample,
    )


class PolicyImprover:
    """Args:
    phi: FeatureMap. learner: Learner (see learners.py).
    behavior: exploration Policy (bound to the current Q at each collection).
    collect_fn: behavior -> Trajectories (see make_collect_fn; any other acquisition
        method can be plugged in).
    pi_cfg: PIConfig (n_iter, data, next_action, warm_start, selector, selector_kwargs).
    theta0: (d,) initial parameters (zeros if None; note that theta = 0 makes the first
        greedy policy an arbitrary tie-break).
    callback: callback(i, theta, improver) -> dict, called after each iteration with
        i = 1..n_iter (e.g. MC errors); results stored in PIResult.history.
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
    ):
        self.phi, self.learner, self.behavior = phi, learner, behavior
        self.collect_fn, self.cfg, self.callback = collect_fn, pi_cfg, callback
        self.theta0 = np.zeros(phi.dim) if theta0 is None else np.asarray(theta0, float)
        self._greedy = GreedyPolicy(pi_cfg.selector, dict(pi_cfg.selector_kwargs))
        self.selector = self._greedy.selector
        self._warned_double = (
            False  # warn only once if the learner cannot use the second sample
        )

    def greedy_policy(self, theta: np.ndarray) -> GreedyPolicy:
        """Deterministic greedy policy for theta (what MC evaluation should evaluate)."""
        g = GreedyPolicy(self.cfg.selector, dict(self.cfg.selector_kwargs))
        g.bind(self.phi.q_fn(theta))
        return g

    def _bootstrap_actions(self, q_fn, X, Un):
        """Bootstrap action u' at the next states X, following cfg.next_action.
        X: (T, M, 3) next states, Un: (T, M) action the behavior took there -> (T, M).
        """
        if self.cfg.next_action == "greedy":
            return self.selector.select(q_fn, X)  # greedy for the current Q
        if self.cfg.next_action == "behavior":
            return Un  # action actually taken by the behavior
        raise ValueError(f"unknown next_action '{self.cfg.next_action}'")

    def run(self) -> PIResult:
        cfg, theta = self.cfg, self.theta0.copy()
        thetas, history, traj = [theta.copy()], [], None
        for i in range(1, cfg.n_iter + 1):
            q_fn = self.phi.q_fn(theta)
            if traj is None or cfg.data == "fresh":
                self.behavior.bind(q_fn)
                traj = self.collect_fn(
                    self.behavior
                )  # X (T,M,3), ... (+ Xn2, Un2, W2 if double_sample)

            # bootstrap action for the trajectory's next state x' (as before)
            next_U = self._bootstrap_actions(q_fn, traj.Xn, traj.Un)  # (T, M)

            # second next state x'' (same (x, u), independent noise): same rule, only if it was collected
            kwargs = {}
            if traj.double:
                if getattr(self.learner, "uses_double_sample", False):
                    kwargs["next_U2"] = self._bootstrap_actions(
                        q_fn, traj.Xn2, traj.Un2
                    )  # (T, M)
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
