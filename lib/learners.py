"""Q-function approximation learners, close to the algorithm boxes (discounted).

Conventions: Q_theta(x, u) = theta . psi(x, u), psi = phi (FeatureMap), d = phi.dim.
    Delta psi_k = psi(x_k, u_k) - RHO * psi(x_{k+1}, u'_{k+1}),   c_k = c(x_k, u_k)
Trace decay is RHO * lam. No sampling happens in here: randomness enters only through
the data (behavior policy + data acquisition) and the `next_U` that the caller passes.

Common interface:
    fit(traj, next_U=None, theta0=None) -> theta (d,)
        traj:   data.Trajectories (T steps, M chains). Sequential learners need M == 1.
        next_U: (T, M) or (N,) inputs u'_{k+1} used to bootstrap, i.e. phi(x_{k+1}) for
                the evaluated policy phi. traj.Un -> on-policy; selector(Xn) -> greedy.
                Ignored by QLambda, which takes the greedy action itself.
        theta0: starting point (d,) for iterative learners (zeros if None); ignored by
                the least-squares learners.
Learners with `uses_stepsize = True` receive a StepSize (schedule(k), k >= 1).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Tuple, Union

import numpy as np

from config import LEARNERS
from data import Trajectories
from env import RHO
from defaults import (
    DEFAULT_BRM_W,
    DEFAULT_LAM,
    DEFAULT_LSTD_REG,
    DEFAULT_SELECTOR,
    GREEDY_TOL,
)
from policies import make_selector


class Learner(ABC):
    uses_stepsize = False

    def __init__(self, phi, rho: float = RHO):
        self.phi, self.rho = phi, rho

    @abstractmethod
    def fit(self, traj: Trajectories, next_U=None, theta0=None) -> np.ndarray:
        """Return theta (d,)."""

    # ------------------------------------------------------------------ helpers
    def _init_theta(self, theta0):
        return (
            np.zeros(self.phi.dim) if theta0 is None else np.array(theta0, dtype=float)
        )

    def _batch(self, traj: Trajectories, next_U):
        """Flattened batch: Psi (N, d), PsiN (N, d), C (N,), dPsi (N, d)."""
        if next_U is None:
            raise ValueError(f"{type(self).__name__} needs next_U")
        f = traj.flatten()
        Psi = self.phi(f["X"], f["U"])  # (N, d)
        PsiN = self.phi(f["Xn"], np.asarray(next_U).reshape(-1))  # (N, d)
        return Psi, PsiN, f["C"], Psi - self.rho * PsiN

    @staticmethod
    def _chain(traj: Trajectories):
        """Single-chain view: X (T,3), U (T,), C (T,), Xn (T,3), first (T,)."""
        if traj.M != 1:
            raise NotImplementedError(
                "sequential learners currently support a single chain (M == 1)"
            )
        return traj.X[:, 0], traj.U[:, 0], traj.C[:, 0], traj.Xn[:, 0], traj.first


def _solve(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve A theta = b; least-squares fallback if A is singular."""
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, b, rcond=None)[0]


# ----------------------------------------------------------------------------
# Batch (least-squares) policy evaluation
# ----------------------------------------------------------------------------
@LEARNERS.register("lstd")
class LSTD(Learner):
    """LSTD-Q: A = mean psi_k dPsi_k^T, b = mean psi_k c_k, theta = A^{-1} b.

    Args: reg: ridge added to A (A + reg I) for numerical safety, 0 = exact box.
    Cost: O(N d^2) memory-light (an (N,d) pass), one d x d solve.
    """

    def __init__(self, phi, rho: float = RHO, reg: float = DEFAULT_LSTD_REG):
        super().__init__(phi, rho)
        self.reg = reg

    def fit(self, traj, next_U=None, theta0=None):
        Psi, _, C, dPsi = self._batch(traj, next_U)
        N = Psi.shape[0]
        A = Psi.T @ dPsi / N + self.reg * np.eye(self.phi.dim)  # (d, d)
        b = Psi.T @ C / N  # (d,)
        return _solve(A, b)


@LEARNERS.register("brm")
class BRM(Learner):
    """Least-squares Bellman-residual minimization:
    R = mean dPsi dPsi^T, b = mean dPsi c, theta = (W + R)^{-1} b.

    Args: W: float (-> W * I) or (d, d) positive definite matrix.
    Note: with one next-state sample per (x, u) this is biased (variance of the
    bootstrapped term), unlike LSTD.
    """

    def __init__(
        self, phi, rho: float = RHO, W: Union[float, np.ndarray] = DEFAULT_BRM_W
    ):
        super().__init__(phi, rho)
        self.W = W * np.eye(phi.dim) if np.isscalar(W) else np.asarray(W, float)

    def fit(self, traj, next_U=None, theta0=None):
        _, _, C, dPsi = self._batch(traj, next_U)
        N = dPsi.shape[0]
        R = dPsi.T @ dPsi / N  # (d, d)
        b = dPsi.T @ C / N  # (d,)
        return _solve(self.W + R, b)


# ----------------------------------------------------------------------------
# Online (sequential, single chain)
# ----------------------------------------------------------------------------
class _SequentialLearner(Learner):
    """Adds: stepsize, lam, optional theta snapshots every `record_every` updates
    (list of (k, theta) in `self.history`, for learning curves)."""

    uses_stepsize = True

    def __init__(
        self,
        phi,
        stepsize,
        rho: float = RHO,
        lam: float = DEFAULT_LAM,
        record_every: Optional[int] = None,
    ):
        super().__init__(phi, rho)
        self.stepsize, self.lam, self.record_every = stepsize, lam, record_every
        self.history: List[Tuple[int, np.ndarray]] = []

    def _record(self, k, theta):
        if self.record_every and (k + 1) % self.record_every == 0:
            self.history.append((k + 1, theta.copy()))


@LEARNERS.register("td_lambda")
class TDLambda(_SequentialLearner):
    """TD(lambda) with linear Q, one pass over the chain (the box, discounted):
        e_k = RHO lam e_{k-1} + psi_k
        D   = -Q(x_k, u_k) + c_k + RHO Q(x_{k+1}, u'_{k+1})
        theta <- theta + alpha_{k+1} D e_k
    Traces are zeroed where traj.first is True (episode restarts).

    u'_{k+1} = next_U[k]. lam > 0 is consistent only if next_U is the action the data
    policy actually took (traj.Un, on-policy); lam = 0 is fine with any policy.
    Args: stepsize (StepSize), lam in [0, 1], rho, record_every.
    """

    def fit(self, traj, next_U=None, theta0=None):
        if next_U is None:
            raise ValueError("TDLambda needs next_U")
        X, U, C, Xn, first = self._chain(traj)
        Psi = self.phi(X, U)  # (T, d)
        PsiN = self.phi(Xn, np.asarray(next_U).reshape(-1))  # (T, d)
        theta, e = self._init_theta(theta0), np.zeros(self.phi.dim)
        self.history = []
        for k in range(len(C)):
            if first[k]:
                e[:] = 0.0
            e = self.rho * self.lam * e + Psi[k]
            D = C[k] + self.rho * PsiN[k] @ theta - Psi[k] @ theta
            theta = theta + self.stepsize(k + 1) * D * e
            self._record(k, theta)
        return theta


@LEARNERS.register("q_lambda")
class QLambda(_SequentialLearner):
    """Watkins's Q(lambda), linear Q, one pass over the chain (the box, discounted):
        u*_k   = argmin_u Q(x_k, u)           (selector)
        e_k    = RHO lam e_{k-1} + psi_k   if u_k is greedy, else psi_k
        u*_{k+1} = argmin_u Q(x_{k+1}, u)
        D      = -Q(x_k, u_k) + c_k + RHO Q(x_{k+1}, u*_{k+1})
        theta <- theta + alpha_{k+1} D e_k
    `next_U` is ignored (the bootstrap action is greedy for the current theta).
    "u_k in U*_k" is tested as |u_k - u*_k| <= tol, so with continuous exploration the
    trace is cut at (almost) every step unless the behavior hits the greedy action
    (epsilon-greedy, or a bound hit through clipping).

    Args: stepsize, lam, rho, selector ("quadratic_in_u" | "grid"), selector_kwargs,
    tol (float, absolute, in units of u), record_every.
    """

    def __init__(
        self,
        phi,
        stepsize,
        rho: float = RHO,
        lam: float = DEFAULT_LAM,
        selector: str = DEFAULT_SELECTOR,
        selector_kwargs: Optional[dict] = None,
        tol: float = GREEDY_TOL,
        record_every: Optional[int] = None,
    ):
        super().__init__(phi, stepsize, rho, lam, record_every)
        self.selector = make_selector(selector, **(selector_kwargs or {}))
        self.tol = tol

    def fit(self, traj, next_U=None, theta0=None):
        X, U, C, Xn, first = self._chain(traj)
        Psi = self.phi(X, U)  # (T, d)
        theta, e = self._init_theta(theta0), np.zeros(self.phi.dim)
        self.history = []
        for k in range(len(C)):
            if first[k]:
                e[:] = 0.0
            q_fn = self.phi.q_fn(theta)
            pair = np.stack([X[k], Xn[k]])  # (2, 3)
            u_star, u_star_next = self.selector.select(q_fn, pair)  # each scalar
            e = (
                self.rho * self.lam * e + Psi[k]
                if abs(U[k] - u_star) <= self.tol
                else Psi[k].copy()
            )
            q_next = q_fn(Xn[k][None], np.array([u_star_next]))[0]
            D = C[k] + self.rho * q_next - Psi[k] @ theta
            theta = theta + self.stepsize(k + 1) * D * e
            self._record(k, theta)
        return theta
