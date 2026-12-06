"""Step-size schedules alpha_k, registered by name (cfg.stepsize).

Interface: schedule(k) -> float, with k = 1, 2, ... the update counter (alpha_{k+1}
in the algorithm boxes is used for the update at index k).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from config import STEPSIZES
from defaults import DEFAULT_ALPHA, DEFAULT_K0, DEFAULT_POLY_POWER


class StepSize(ABC):
    @abstractmethod
    def __call__(self, k: int) -> float:
        """k >= 1 -> alpha_k (float)."""


@STEPSIZES.register("constant")
class Constant(StepSize):
    """alpha_k = alpha."""

    def __init__(self, alpha: float = DEFAULT_ALPHA):
        self.alpha = alpha

    def __call__(self, k):
        return self.alpha


@STEPSIZES.register("inverse_time")
class InverseTime(StepSize):
    """alpha_k = alpha0 / (1 + (k - 1) / k0). Robbins-Monro type (sum alpha = inf,
    sum alpha^2 < inf); k0 sets how many updates it stays near alpha0."""

    def __init__(self, alpha0: float = DEFAULT_ALPHA, k0: float = DEFAULT_K0):
        self.alpha0, self.k0 = alpha0, k0

    def __call__(self, k):
        return self.alpha0 / (1.0 + (k - 1) / self.k0)


@STEPSIZES.register("polynomial")
class Polynomial(StepSize):
    """alpha_k = alpha0 / (1 + (k - 1) / k0) ** power, power in (0.5, 1]. power = 1 is inverse_time."""

    def __init__(
        self,
        alpha0: float = DEFAULT_ALPHA,
        k0: float = DEFAULT_K0,
        power: float = DEFAULT_POLY_POWER,
    ):
        self.alpha0, self.k0, self.power = alpha0, k0, power

    def __call__(self, k):
        return self.alpha0 / (1.0 + (k - 1) / self.k0) ** self.power
