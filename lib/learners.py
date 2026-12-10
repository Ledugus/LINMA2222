"""Q-function approximation learners, close to the algorithm boxes (discounted).

Conventions: Q_theta(x, u) = theta . psi(x, u), psi = phi (FeatureMap), d = phi.dim.
    Delta psi_k = psi(x_k, u_k) - RHO * psi(x_{k+1}, u'_{k+1}),   c_k = c(x_k, u_k)
Trace decay is RHO * lam. No sampling happens in here: randomness enters only through
the data (behavior policy + data acquisition) and the `next_U` that the caller passes.

Common interface:
    fit(traj, next_U=None, theta0=None, next_U2=None) -> theta (d,)
        traj:    data.Trajectories (T steps, M chains). Sequential learners need M == 1.
        next_U:  (T, M) or (N,) inputs u'_{k+1} used to bootstrap, i.e. phi(x_{k+1}) for
                 the evaluated policy phi. traj.Un -> on-policy; selector(Xn) -> greedy.
                 Ignored by QLambda, which takes the greedy action itself.
        theta0:  starting point (d,) for iterative learners (zeros if None); ignored by
                 the least-squares learners.
        next_U2: (T, M) or (N,) bootstrap inputs u''_{k+1} at the SECOND next state
                 traj.Xn2 (same rule as next_U). Required when traj.double is True
                 (data collected with double_sample=True), forbidden otherwise.
                 Ignored by QLambda (greedy again).
Learners with `uses_stepsize = True` receive a StepSize (schedule(k), k >= 1).
All learners here set `uses_double_sample = True` (read by PolicyImprover).

Double sampling: every (x_k, u_k) has two next states x' (followed by the chain) and x''
(independent given (x_k, u_k)). Both share the same cost c_k.
    BRM          -> the unbiased estimator (cross term Delta psi' Delta psi''^T).
    LSTD         -> A uses both next states (no bias to fix, lower variance).
    LSTD(lam)    -> bootstrap feature = mean of psi(x'), psi(x''); traces stay on the chain.
    TD(lam), Q(lam) -> bootstrap value = mean of the two next-state values (variance only).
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
    uses_double_sample = True  # fit() accepts next_U2 and exploits traj.Xn2

    def __init__(self, phi, rho: float = RHO):
        self.phi, self.rho = phi, rho

    @abstractmethod
    def fit(
        self, traj: Trajectories, next_U=None, theta0=None, next_U2=None
    ) -> np.ndarray:
        """Return theta (d,)."""

    # ------------------------------------------------------------------ helpers
    def _init_theta(self, theta0):
        return (
            np.zeros(self.phi.dim) if theta0 is None else np.array(theta0, dtype=float)
        )

    @staticmethod
    def _second(traj: Trajectories, next_U2) -> bool:
        """True if the second next state must be used; checks that the call is consistent
        (a missing next_U2 on double data would silently make BRM biased again)."""
        if next_U2 is None:
            if traj.double:
                raise ValueError(
                    "traj holds a second next state (double_sample=True) but next_U2 "
                    "was not given: pass next_U2 (bootstrap inputs at traj.Xn2)"
                )
            return False
        if not traj.double:
            raise ValueError(
                "next_U2 given but traj has no second next state "
                "(collect with double_sample=True)"
            )
        return True

    def _batch(self, traj: Trajectories, next_U):
        """Flattened batch: Psi (N, d), PsiN (N, d), C (N,), dPsi (N, d)."""
        if next_U is None:
            raise ValueError(f"{type(self).__name__} needs next_U")
        f = traj.flatten()
        Psi = self.phi(f["X"], f["U"])  # (N, d)
        PsiN = self.phi(f["Xn"], np.asarray(next_U).reshape(-1))  # (N, d)
        return Psi, PsiN, f["C"], Psi - self.rho * PsiN

    def _batch2(self, traj: Trajectories, next_U, next_U2):
        """Like _batch, with the second next state: Psi (N, d), C (N,), dPsi (N, d),
        dPsi2 (N, d). dPsi2 is None if traj has no second sample (single-sample case).
        dPsi2 = Psi - RHO * psi(x'', u'')."""
        Psi, _, C, dPsi = self._batch(traj, next_U)
        if not self._second(traj, next_U2):
            return Psi, C, dPsi, None
        f2 = traj.second().flatten()  # same (x, u, c), Xn <- Xn2
        PsiN2 = self.phi(f2["Xn"], np.asarray(next_U2).reshape(-1))  # (N, d)
        return Psi, C, dPsi, Psi - self.rho * PsiN2

    @staticmethod
    def _chain(traj: Trajectories):
        """Single-chain view: X (T,3), U (T,), C (T,), Xn (T,3), first (T,)."""
        if traj.M != 1:
            raise NotImplementedError(
                "sequential learners currently support a single chain (M == 1)"
            )
        return traj.X[:, 0], traj.U[:, 0], traj.C[:, 0], traj.Xn[:, 0], traj.first

    def _chain_next_psi(self, traj: Trajectories, next_U, next_U2):
        """Bootstrap features psi(x_{k+1}, u'_{k+1}) along the chain, (T, d).
        With a second sample: mean of the two next-state features (the TD error is linear
        in them, so this equals averaging the two TD errors)."""
        if next_U is None:
            raise ValueError(f"{type(self).__name__} needs next_U")
        Xn = traj.Xn[:, 0]
        PsiN = self.phi(Xn, np.asarray(next_U).reshape(-1))  # (T, d)
        if self._second(traj, next_U2):
            PsiN2 = self.phi(traj.Xn2[:, 0], np.asarray(next_U2).reshape(-1))
            PsiN = 0.5 * (PsiN + PsiN2)
        return PsiN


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

    Double sample: A = mean psi_k (dPsi'_k + dPsi''_k)^T / 2 (both next states used).
    LSTD is already unbiased with one sample, so this only reduces the variance.

    Args: reg: ridge added to A (A + reg I) for numerical safety, 0 = exact box.
    Cost: O(N d^2) memory-light (an (N,d) pass), one d x d solve.
    """

    def __init__(self, phi, rho: float = RHO, reg: float = DEFAULT_LSTD_REG):
        super().__init__(phi, rho)
        self.reg = reg

    def fit(self, traj, next_U=None, theta0=None, next_U2=None):
        Psi, C, dPsi, dPsi2 = self._batch2(traj, next_U, next_U2)
        N = Psi.shape[0]
        if dPsi2 is not None:
            dPsi = 0.5 * (dPsi + dPsi2)  # (N, d): mean of the two next-state terms
        A = Psi.T @ dPsi / N + self.reg * np.eye(self.phi.dim)  # (d, d)
        b = Psi.T @ C / N  # (d,)
        return _solve(A, b)


@LEARNERS.register("brm")
class BRM(Learner):
    """Least-squares Bellman-residual minimization:
    R = mean dPsi dPsi^T, b = mean dPsi c, theta = (W + R)^{-1} b.

    Single sample (traj.double False): biased, because E[dPsi dPsi^T] contains the variance
    of the bootstrapped term psi(x', u').

    Double sample: dPsi' and dPsi'' share (x, u) but have independent next states, so
        R = mean (dPsi' dPsi''^T + dPsi'' dPsi'^T) / 2     (symmetrized, (d, d))
        b = mean (dPsi' + dPsi'') c / 2
    has E[dPsi' dPsi''^T] = E[E[dPsi|x,u] E[dPsi|x,u]^T]: no variance term, no bias.
    The symmetrized R is not guaranteed positive semi-definite on a finite sample, so keep
    W > 0 (W + R must stay invertible).

    Args: W: float (-> W * I) or (d, d) positive definite matrix.
    """

    def __init__(
        self, phi, rho: float = RHO, W: Union[float, np.ndarray] = DEFAULT_BRM_W
    ):
        super().__init__(phi, rho)
        self.W = W * np.eye(phi.dim) if np.isscalar(W) else np.asarray(W, float)

    def fit(self, traj, next_U=None, theta0=None, next_U2=None):
        _, C, dPsi, dPsi2 = self._batch2(traj, next_U, next_U2)
        N = dPsi.shape[0]
        if dPsi2 is None:  # single sample (biased)
            R = dPsi.T @ dPsi / N  # (d, d)
            b = dPsi.T @ C / N  # (d,)
        else:  # double sampling (unbiased)
            M = dPsi.T @ dPsi2 / N  # (d, d) cross term
            R = 0.5 * (M + M.T)
            b = 0.5 * (dPsi + dPsi2).T @ C / N  # (d,)
        return _solve(self.W + R, b)


@LEARNERS.register("lstd_lambda")
class LSTDLambda(Learner):
    """LSTD(lambda), discounted.

    Eligibility traces (on the chain x -> x'):
        e_k = rho * lam * e_{k-1} + psi_k

    Empirical system:
        A = mean e_k (psi_k - rho * psi_{k+1})^T
        b = mean e_k c_k

        theta = A^{-1} b

    Traces are zeroed where traj.first is True (episode restarts).
    Double sample: psi_{k+1} is replaced by (psi(x'_{k+1}) + psi(x''_{k+1})) / 2. The trace e_k
    only depends on the past of the chain, hence is independent of x'' given (x_k, u_k), so
    this keeps the same expectation with less variance. lam > 0 still needs on-policy data.

    Args: lam in [0, 1], rho, reg (ridge regularization).
    """

    def __init__(
        self,
        phi,
        rho: float = RHO,
        lam: float = DEFAULT_LAM,
        reg: float = DEFAULT_LSTD_REG,
    ):
        super().__init__(phi, rho)
        self.lam, self.reg = lam, reg

    def fit(self, traj, next_U=None, theta0=None, next_U2=None):
        X, U, C, Xn, first = self._chain(traj)

        Psi = self.phi(X, U)  # (T, d)
        PsiN = self._chain_next_psi(traj, next_U, next_U2)  # (T, d), averaged if double

        T = len(C)
        A = np.zeros((self.phi.dim, self.phi.dim))
        b = np.zeros(self.phi.dim)
        e = np.zeros(self.phi.dim)

        for k in range(T):
            if first[k]:
                e[:] = 0.0

            e = self.rho * self.lam * e + Psi[k]

            dPsi = Psi[k] - self.rho * PsiN[k]

            A += np.outer(e, dPsi)
            b += e * C[k]

        A /= T
        b /= T

        A += self.reg * np.eye(self.phi.dim)

        return _solve(A, b)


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
    Double sample: Q(x_{k+1}, u'_{k+1}) is replaced by the mean of Q(x', u') and Q(x'', u'')
    (a semi-gradient method has no double-sampling bias, so this only lowers the noise of D).
    The trace stays on the chain x'.
    Args: stepsize (StepSize), lam in [0, 1], rho, record_every.
    """

    def fit(self, traj, next_U=None, theta0=None, next_U2=None):
        X, U, C, Xn, first = self._chain(traj)
        Psi = self.phi(X, U)  # (T, d)
        PsiN = self._chain_next_psi(traj, next_U, next_U2)  # (T, d), averaged if double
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
    `next_U` and `next_U2` are ignored (the bootstrap action is greedy for the current theta).
    Double sample (traj.double): the bootstrap value is the mean of
    Q(x', u*(x')) and Q(x'', u*(x'')), each with its own greedy action.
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

    def fit(self, traj, next_U=None, theta0=None, next_U2=None):
        X, U, C, Xn, first = self._chain(traj)
        Xn2 = traj.Xn2[:, 0] if traj.double else None  # (T, 3) second next states
        Psi = self.phi(X, U)  # (T, d)
        theta, e = self._init_theta(theta0), np.zeros(self.phi.dim)
        self.history = []
        for k in range(len(C)):
            if first[k]:
                e[:] = 0.0
            q_fn = self.phi.q_fn(theta)
            # states where the greedy action is needed: x_k, x'_{k+1} (and x''_{k+1})
            states = [X[k], Xn[k]] + ([Xn2[k]] if Xn2 is not None else [])
            u_star_all = self.selector.select(q_fn, np.stack(states))  # (2 or 3,)
            u_star, u_star_next = u_star_all[0], u_star_all[1:]  # scalar, (1 or 2,)
            e = (
                self.rho * self.lam * e + Psi[k]
                if abs(U[k] - u_star) <= self.tol
                else Psi[k].copy()
            )
            q_next = q_fn(np.stack(states[1:]), np.asarray(u_star_next)).mean()
            D = C[k] + self.rho * q_next - Psi[k] @ theta
            theta = theta + self.stepsize(k + 1) * D * e
            self._record(k, theta)
        return theta
