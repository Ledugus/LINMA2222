"""Environment: constants, dynamics, cost, seeding and initial-state samplers.

Convention: x = [q, za, zu] (last axis, size 3), u scalar, w scalar standard normal.
All functions are batched: any number of leading dims, broadcast like numpy.
Cost is MINIMIZED, discounted by RHO.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Sequence, List

import numpy as np
from scipy.stats import norm
from defaults import (
    OMEGA_A,
    OMEGA_U,
    GAMMA,
    Q_MAX,
    SIGMA,
    BETA,
    STATE_DIM,
    DEFAULT_Q_CUTS,
    DEFAULT_ZA_CUTS,
)

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------

F = np.diag([1.0, 1.0 - OMEGA_A, 1.0 - OMEGA_U])  # (3, 3)
G = np.array([[1.0], [0.0], [OMEGA_U * BETA]])  # (3, 1)
D = np.array([0.0, OMEGA_A * SIGMA, 0.0])  # (3,)

Q = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]])
S = np.array([GAMMA, 1, 1])
R = 0

# Stationary std of za under za+ = (1 - OMEGA_A) za + OMEGA_A * SIGMA * w
ZA_STD = OMEGA_A * SIGMA / np.sqrt(1.0 - (1.0 - OMEGA_A) ** 2)


# ----------------------------------------------------------------------------
# Dynamics and cost
# ----------------------------------------------------------------------------
def clip_u(X, U):
    """Project U onto the feasible set 0 <= q + u <= Q_MAX.

    X: (..., 3), U: (...) -> (...)   (feasible interval is [-q, Q_MAX - q])
    """
    return np.clip(U, -X[..., 0], Q_MAX - X[..., 0])


def model_step(X, U, W, noise_scale: float = 1.0):
    """One transition x+ = F x + G u + D w. U is NOT clipped here (call clip_u first).

    X: (..., 3), U: (...), W: (...)  -> (..., 3)
    The three arguments broadcast against each other, e.g. a single (x, u) with
    W of shape (M,) gives (M, 3); X (B, 3), U (B,), W (M, B) gives (M, B, 3).
    """
    return (
        X @ F.T
        + np.asarray(U)[..., None] * G[:, 0]
        + np.asarray(W)[..., None] * D * noise_scale
    )


def cost(X, U):
    """Stage cost c(x, u) = -((q + u)(za + zu) + GAMMA q u).

    X: (..., 3), U: (...) -> (...)
    """
    q, za, zu = X[..., 0], X[..., 1], X[..., 2]
    return -((q + U) * (za + zu) + GAMMA * q * U)


# ----------------------------------------------------------------------------
# Seeding
# ----------------------------------------------------------------------------
def make_rngs(
    seed: int,
    names: Sequence[str] = ("init", "noise", "explore", "eval", "noise2", "explore2"),
) -> Dict[str, np.random.Generator]:
    """Independent generators from one master seed (via SeedSequence.spawn).

    Each factor has its own stream, so changing e.g. the exploration policy does
    not change the noise draws (common random numbers across experiments).
    Returns {name: Generator}.
    """
    children = np.random.SeedSequence(seed).spawn(len(names))
    return {n: np.random.default_rng(c) for n, c in zip(names, children)}


# ----------------------------------------------------------------------------
# Initial-state samplers
# ----------------------------------------------------------------------------
class InitSampler(ABC):
    @abstractmethod
    def __call__(self, n: int, rng) -> np.ndarray: ...

    def weights(self, n: int) -> np.ndarray:
        """(n,) weights of the n sampled states under the target distribution (sum 1). Default: equal."""
        return np.full(n, 1.0 / n)

    def groups(self, n: int) -> Dict[str, List[str]]:
        """{name: n labels}, e.g. the stratum of each state, for tables. Default: none."""
        return {}


class UniformInit(InitSampler):
    """q ~ U[q_lo, q_hi], za ~ N(0, ZA_STD^2) or 0, zu ~ N(0, zu_std^2).

    Args:
        q_range: (q_lo, q_hi), defaults to the full range (0, Q_MAX).
        za: "stationary" (draw from the stationary law of za) or "zero".
        zu_std: std of the initial zu (0.0 -> zu starts at 0).
    """

    def __init__(
        self, q_range=(0.0, Q_MAX), za: str = "stationary", zu_std: float = 0.0
    ):
        self.q_range, self.za, self.zu_std = tuple(q_range), za, zu_std

    def __call__(self, n, rng):
        X = np.zeros((n, STATE_DIM))
        X[:, 0] = rng.uniform(*self.q_range, size=n)
        if self.za == "stationary":
            X[:, 1] = ZA_STD * rng.standard_normal(n)
        X[:, 2] = self.zu_std * rng.standard_normal(n)
        return X


class FixedInit(InitSampler):
    """Every chain starts at the same state x0 (shape (3,)). Returns (n, 3)."""

    def __init__(self, x0=(Q_MAX / 2, 0.0, 0.0)):
        self.x0 = np.asarray(x0, dtype=float)

    def __call__(self, n, rng):
        return np.broadcast_to(self.x0, (n, STATE_DIM)).copy()


class StratifiedInit(InitSampler):
    """Stratified start states: q in strata of [0, Q_MAX] (edges at fractions q_cuts) crossed with
    strata of za (cuts in stationary standard deviations), zu = N(0, zu_std^2).

    Defaults: q strata 0-5%, 5-25%, 25-75%, 75-95%, 95-100% and za strata <-1σ, -1..1σ, >1σ, i.e. 15
    cells, two of the q strata hug the clip bounds. State i goes to cell i mod 15, so any n >= 15
    covers all cells (offset by q-stratum so the cells mix), and within a cell the points are a Latin
    hypercube (spread, not clumped).
    weights(n): P(cell) / (number of states in the cell), so sum_p w_p f(x_p) estimates the expectation
    under nu = uniform q x stationary za. Needs n >= number of cells.
    """

    def __init__(
        self,
        q_cuts=DEFAULT_Q_CUTS,
        za_cuts=DEFAULT_ZA_CUTS,
        zu_std: float = 0.0,
        weighted: bool = True,
    ):
        self.q_edges = np.concatenate([[0.0], np.asarray(q_cuts, float), [1.0]])
        self.z_edges = np.concatenate([[-np.inf], np.asarray(za_cuts, float), [np.inf]])
        if np.any(np.diff(self.q_edges) <= 0) or np.any(np.diff(self.z_edges) <= 0):
            raise ValueError(
                "q_cuts must increase inside (0, 1) and za_cuts must increase"
            )
        self.nq, self.nz = len(self.q_edges) - 1, len(self.z_edges) - 1
        self.n_cells = self.nq * self.nz
        self.p_q = np.diff(self.q_edges)
        self.p_z = np.diff(norm.cdf(self.z_edges))
        self.zu_std = zu_std
        self.weighted = weighted

    def _cells(self, n):
        c = np.arange(n) % self.n_cells
        qi = c % self.nq
        zi = (c // self.nq + qi) % self.nz
        return qi, zi

    def __call__(self, n, rng):
        qi, zi = self._cells(n)
        cell = qi * self.nz + zi
        uq, uz = np.empty(n), np.empty(n)
        for c in np.unique(cell):  # Latin hypercube inside each cell
            idx = np.flatnonzero(cell == c)
            m = len(idx)
            uq[idx] = (rng.permutation(m) + rng.uniform(size=m)) / m
            uz[idx] = (rng.permutation(m) + rng.uniform(size=m)) / m
        X = np.zeros((n, 3))
        X[:, 0] = Q_MAX * (self.q_edges[qi] + uq * self.p_q[qi])
        c_lo, c_hi = norm.cdf(self.z_edges[zi]), norm.cdf(self.z_edges[zi + 1])
        X[:, 1] = ZA_STD * norm.ppf(
            np.clip(c_lo + uz * (c_hi - c_lo), 1e-12, 1 - 1e-12)
        )
        X[:, 2] = self.zu_std * rng.standard_normal(n)
        return X

    def weights(self, n):
        if n < self.n_cells:
            raise ValueError(
                f"stratified sampler needs at least {self.n_cells} states (one per cell), got {n}"
            )
        if not self.weighted:
            return np.full(n, 1.0 / n)
        qi, zi = self._cells(n)
        counts = np.zeros((self.nq, self.nz))
        np.add.at(counts, (qi, zi), 1.0)
        return np.outer(self.p_q, self.p_z)[qi, zi] / counts[qi, zi]

    def groups(self, n):
        qi, zi = self._cells(n)
        ql = [
            f"{self.q_edges[a]:.0%}-{self.q_edges[a + 1]:.0%}" for a in range(self.nq)
        ]

        def zl(b):
            lo, hi = self.z_edges[b], self.z_edges[b + 1]
            return (
                f"<{hi:g}σ"
                if np.isinf(lo)
                else (f">{lo:g}σ" if np.isinf(hi) else f"{lo:g}..{hi:g}σ")
            )

        return {"q stratum": [ql[a] for a in qi], "za stratum": [zl(b) for b in zi]}
