"""Feature maps phi(x, u) for linear approximation Q(x, u) ~ theta . phi(x, u).

Interface: phi(X, U) with X (..., 3), U (...) -> (..., d). Concrete maps live in
features_examples.py; this file holds the base class, shared input scaling and
combinators.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, List, Sequence

import numpy as np
from config import FEATURES
from env import Q_MAX
from defaults import (
    DEFAULT_KNOTS,
    Z_DIM,
    DEFAULT_Q_SCALE,
    DEFAULT_U_SCALE,
    DEFAULT_SAT_SCALE,
)


def to_z(X, U, q_scale: float = DEFAULT_Q_SCALE, u_scale: float = DEFAULT_U_SCALE):
    """Scaled raw inputs z = [q/q_scale, za, zu, u/u_scale].

    X: (..., 3), U: (...) -> (..., 4).  X and U are broadcast against each other
    (so X[..., None, :] with U of shape (..., K) works, which the grid action
    selector relies on). Scaling q and u by Q_MAX keeps all inputs O(1), which
    matters: unscaled q^2 ~ 1e6 would make TD badly conditioned.
    """
    q, za, zu = X[..., 0], X[..., 1], X[..., 2]
    q, za, zu, u = np.broadcast_arrays(q / q_scale, za, zu, np.asarray(U) / u_scale)
    return np.stack([q, za, zu, u], axis=-1)


class FeatureMap(ABC):
    """Base class. Subclasses set `dim` and `names` and implement __call__."""

    dim: int
    names: List[str]

    @abstractmethod
    def __call__(self, X, U):
        """X: (..., 3), U: (...) -> (..., dim)."""

    def q_values(self, theta, X, U):
        """Q(x, u) = phi(x, u) . theta.   theta: (dim,) -> (...)."""
        return self(X, U) @ theta

    def q_fn(self, theta) -> Callable:
        """Closure (X, U) -> (...) for a fixed theta; what policies bind to."""
        return lambda X, U: self.q_values(theta, X, U)


class Concat(FeatureMap):
    """Concatenate several feature maps along the last axis.

    parts: sequence of FeatureMap. dim = sum of part dims.
    Example: Concat([LinearFeatures(), QuadraticFeatures()]) -> dim 5 + 10 = 15.
    """

    def __init__(self, parts: Sequence[FeatureMap]):
        self.parts = list(parts)
        self.dim = sum(p.dim for p in self.parts)
        self.names = [n for p in self.parts for n in p.names]

    def __call__(self, X, U):
        return np.concatenate([p(X, U) for p in self.parts], axis=-1)


Z_NAMES = ["q", "za", "zu", "u"]


@FEATURES.register("linear")
class LinearFeatures(FeatureMap):
    """phi = [1, q, za, zu, u] (scaled), dim 5 (4 without bias).

    Args: bias (bool), q_scale / u_scale (floats, default Q_MAX).
    """

    def __init__(
        self,
        bias: bool = True,
        q_scale: float = DEFAULT_Q_SCALE,
        u_scale: float = DEFAULT_U_SCALE,
    ):
        self.bias, self.q_scale, self.u_scale = bias, q_scale, u_scale
        self.names = (["1"] if bias else []) + Z_NAMES
        self.dim = len(self.names)

    def __call__(self, X, U):
        z = to_z(X, U, self.q_scale, self.u_scale)  # (..., 4)
        if self.bias:
            z = np.concatenate([np.ones_like(z[..., :1]), z], axis=-1)
        return z  # (..., dim)


@FEATURES.register("quadratic")
class QuadraticFeatures(FeatureMap):
    """All degree-2 monomials z_i z_j (i <= j) of z = [q, za, zu, u]; dim 10.

    Args:
        cross: if False keep only squares z_i^2 (dim 4).
        q_scale, u_scale: input scaling.
    Contains the cost's terms (q+u)(za+zu) and q*u, so Q^pi is exactly in this
    span for the unconstrained LQ problem (no clipping), up to the constant
    and linear terms, which `Concat` with LinearFeatures adds.
    """

    def __init__(
        self,
        cross: bool = True,
        q_scale: float = DEFAULT_Q_SCALE,
        u_scale: float = DEFAULT_U_SCALE,
    ):
        self.q_scale, self.u_scale = q_scale, u_scale
        i, j = np.triu_indices(Z_DIM)
        if not cross:
            keep = i == j
            i, j = i[keep], j[keep]
        self._i, self._j = i, j
        self.names = [f"{Z_NAMES[a]}*{Z_NAMES[b]}" for a, b in zip(i, j)]
        self.dim = len(self.names)

    def __call__(self, X, U):
        z = to_z(X, U, self.q_scale, self.u_scale)  # (..., 4)
        return z[..., self._i] * z[..., self._j]  # (..., dim)


@FEATURES.register("linear+quadratic")
class LinearPlusQuadratic(Concat):
    """Linear (5) concatenated with quadratic (10): dim 15. Full quadratic basis
    including constant and linear terms."""

    def __init__(
        self,
        cross: bool = True,
        q_scale: float = DEFAULT_Q_SCALE,
        u_scale: float = DEFAULT_U_SCALE,
    ):
        super().__init__(
            [
                LinearFeatures(True, q_scale, u_scale),
                QuadraticFeatures(cross, q_scale, u_scale),
            ]
        )


@FEATURES.register("saturation")
class SaturationFeatures(FeatureMap):
    """Hinge features of the post-decision inventory s = clip(q + u, 0, Q_MAX) / Q_MAX, dim 8.

    Args: lo, hi: knots (a, b) on s (fractions of Q_MAX), 0 < lo < hi < 1.
        sat_scale: "unit" (default) divides each hinge by its width, h_hi = max(0, s - hi) / (1 - hi),
            h_lo = max(0, lo - s) / lo, so both lie in [0, 1] whatever the knots; the squares and the
            products with za, zu are built from these normalized h. "raw": unnormalized hinges (rms
            ~0.01-0.1, cond(C) ~1e5-1e6). Both span the same space (diagonal rescaling): LSTD gives the
            same Q, only the conditioning (and hence TD's speed along these directions) changes.
    """

    def __init__(self, lo: float = 0.2, hi: float = 0.8, sat_scale: str = "unit"):
        if not 0.0 < lo < hi < 1.0:
            raise ValueError(
                f"saturation knots must satisfy 0 < lo < hi < 1, got ({lo}, {hi})"
            )
        if sat_scale not in ("unit", "raw"):
            raise ValueError(f"sat_scale must be 'unit' or 'raw', got '{sat_scale}'")
        self.lo, self.hi, self.sat_scale = lo, hi, sat_scale
        self.names = [
            "h_hi",
            "h_lo",
            "h_hi^2",
            "h_lo^2",
            "h_hi*za",
            "h_lo*za",
            "h_hi*zu",
            "h_lo*zu",
        ]
        self.dim = len(self.names)

    def __call__(self, X, U):
        X = np.asarray(X, float)
        q, za, zu = X[..., 0], X[..., 1], X[..., 2]
        q, za, zu, u = np.broadcast_arrays(q, za, zu, np.asarray(U, float))
        s = np.clip(q + u, 0.0, Q_MAX) / Q_MAX
        hh, hl = np.maximum(0.0, s - self.hi), np.maximum(0.0, self.lo - s)
        if self.sat_scale == "unit":
            hh, hl = hh / (1.0 - self.hi), hl / self.lo
        return np.stack(
            [hh, hl, hh**2, hl**2, hh * za, hl * za, hh * zu, hl * zu], axis=-1
        )


def saturation_parts(sat_scale: str, sat_knots: Sequence[float]) -> List[FeatureMap]:
    """[SaturationFeatures(a, b, sat_scale)] if saturation else []: the block that linear+quadratic appends."""
    lo, hi = sat_knots
    return [SaturationFeatures(float(lo), float(hi), sat_scale)]


@FEATURES.register("linear+quadratic+saturation")
class LinearPlusQuadraticPlusSaturation(Concat):
    """Linear (5) concatenated with quadratic (10): dim 15. Full quadratic basis
    including constant and linear terms. saturation = True appends the 8 hinge features of
    features_saturation.py (dim 23; knots sat_knots, scaling sat_scale); default False = dim 15.
    """

    def __init__(
        self,
        cross: bool = True,
        q_scale: float = DEFAULT_Q_SCALE,
        u_scale: float = DEFAULT_U_SCALE,
        sat_scale: str = DEFAULT_SAT_SCALE,
        sat_knots: tuple = DEFAULT_KNOTS,
    ):
        super().__init__(
            [
                LinearFeatures(True, q_scale, u_scale),
                QuadraticFeatures(cross, q_scale, u_scale),
                SaturationFeatures(sat_knots[0], sat_knots[1], sat_scale),
            ]
        )
