"""Generic approximate policy iteration around any learner with the common interface.

    repeat n_iter times:
        bind behavior to the current Q          (greedy-based behaviors use it)
        data   <- collect_fn(behavior)           (once if data == "fixed", else every iteration)
        next_U <- selector(Xn)  ("greedy")  or  traj.Un  ("behavior")
        theta  <- learner.fit(data, next_U, theta_prev if warm_start)
Policy improvement = greedy with respect to the new theta (via ActionSelector).
Using QLambda in this loop is allowed (it ignores next_U); n_iter = 1 is plain Q-learning.
"""

from __future__ import annotations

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
    keep consuming the same rng streams, so the whole PI run is reproducible."""
    d = cfg.data
    return lambda behavior: collect(
        behavior, d.T, d.M, comp.init, comp.rngs, d.restart_every, d.record_logb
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

    def greedy_policy(self, theta: np.ndarray) -> GreedyPolicy:
        """Deterministic greedy policy for theta (what MC evaluation should evaluate)."""
        g = GreedyPolicy(self.cfg.selector, dict(self.cfg.selector_kwargs))
        g.bind(self.phi.q_fn(theta))
        return g

    def run(self) -> PIResult:
        cfg, theta = self.cfg, self.theta0.copy()
        thetas, history, traj = [theta.copy()], [], None
        for i in range(1, cfg.n_iter + 1):
            q_fn = self.phi.q_fn(theta)
            if traj is None or cfg.data == "fresh":
                self.behavior.bind(q_fn)
                traj = self.collect_fn(self.behavior)  # X (T,M,3), ...
            if cfg.next_action == "greedy":
                next_U = self.selector.select(q_fn, traj.Xn)  # (T, M)
            elif cfg.next_action == "behavior":
                next_U = traj.Un  # (T, M)
            else:
                raise ValueError(f"unknown next_action '{cfg.next_action}'")
            theta = self.learner.fit(traj, next_U, theta if cfg.warm_start else None)
            thetas.append(theta.copy())
            if self.callback is not None:
                history.append(self.callback(i, theta, self))
        return PIResult(np.stack(thetas), history)
