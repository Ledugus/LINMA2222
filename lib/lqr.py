"""Discounted LQR for the clipped problem, with a penalty  lam * u^2  added to the stage cost.

State x = [q, za, zu], input u, dynamics  x+ = F x + G u + D w,  discount RHO.
True stage cost  c = -(q+u)(za+zu) - GAMMA q u  is indefinite (R = 0), so the discounted LQR is only
well posed once lam is large enough. This module provides

    lam_threshold()      smallest lam (infimum) for which the problem is well posed
    lqr_gain(lam)        gain K (3,) of the policy u = -K x
    LQRPolicy(lam)       Policy using that gain (lam defaults to MARGIN * lam_threshold())
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_are

from env import F, G, GAMMA, RHO
from policies import POLICIES, Policy
from defaults import DEFAULT_MARGIN

N_FREQ = 4001  # frequency grid size for the threshold

# stage cost  x'Qx + 2 x'S u + R u^2   (ordering x = [q, za, zu]); R = lam is added later
Q_COST = np.array(
    [[0.0, -0.5, -0.5], [-0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]]
)  # -q za - q zu
S_COST = np.array([[-GAMMA / 2], [-0.5], [-0.5]])  # -GAMMA q u - u za - u zu


def discounted_system(rho: float = RHO):
    """(F~, G~) = (sqrt(rho) F, sqrt(rho) G): the undiscounted equivalent system. Shapes (3,3), (3,1)."""
    a = np.sqrt(rho)
    return a * F, a * G


def popov0(thetas: np.ndarray, rho: float = RHO) -> np.ndarray:
    """Popov function at lam = 0, Pi0(theta) = Psi* M0 Psi, on the frequencies `thetas` (n,) -> (n,).

    M0 = [[Q, S], [S', 0]]. Psi(z) = [(zI - F~)^-1 G~ ; 1] is the response (all states, then u) to a
    unit sinusoidal input at frequency theta; Pi0 is the cost per unit amplitude. Pi = lam + Pi0.
    """
    Ft, Gt = discounted_system(rho)
    M0 = np.block([[Q_COST, S_COST], [S_COST.T, np.zeros((1, 1))]])  # (4, 4)
    out = np.empty(len(thetas))
    for i, th in enumerate(thetas):
        g = np.linalg.solve(np.exp(1j * th) * np.eye(3) - Ft, Gt)  # (3, 1)
        psi = np.vstack([g, [[1.0]]])  # (4, 1)
        out[i] = (psi.conj().T @ M0 @ psi).real[0, 0]
    return out


def lam_threshold(rho: float = RHO, n_freq: int = N_FREQ) -> float:
    """Infimum of the penalties lam for which the discounted LQR is well posed (strict: need lam > it).

    lam* = max over theta in [0, pi] of -Pi0(theta), clipped at 0. For the default constants the
    maximum is at theta = 0, where lam* = GAMMA g_q + g_z (1 + g_q), g_q = a/(1-a),
    g_z = a wu beta / (1 - a(1-wu)), a = sqrt(rho)  (=0.6319 for the default constants).
    """
    thetas = np.linspace(0.0, np.pi, n_freq)
    return float(max(0.0, np.max(-popov0(thetas, rho))))


def lqr_gain(
    lam: float | None = None, rho: float = RHO, margin: float = DEFAULT_MARGIN
) -> np.ndarray:
    """Gain K (3,) of u = -K [q, za, zu] for the penalty lam (default margin * lam_threshold()).

    Solves the discounted ARE through solve_discrete_are on (F~, G~, Q, R = lam, S):
        F~'XF~ - X - (F~'XG~ + S)(lam + G~'XG~)^-1 (G~'XF~ + S') + Q = 0,
        K = (lam + G~'XG~)^-1 (G~'XF~ + S').
    Raises ValueError if lam <= threshold or if the returned X is not a stabilizing solution
    (scipy may return a non-solution without error, so the residual, lam + G~'XG~ > 0 and the
    closed-loop eigenvalues of F~ - G~K are checked).
    """
    thr = lam_threshold(rho)
    lam = margin * thr if lam is None else float(lam)
    if lam <= thr:
        raise ValueError(
            f"lam = {lam:.4g} <= threshold {thr:.4g}: the discounted LQR is not well posed"
        )
    Ft, Gt = discounted_system(rho)
    R = np.array([[lam]])
    X = solve_discrete_are(Ft, Gt, Q_COST, R, s=S_COST)
    H = R + Gt.T @ X @ Gt
    K = np.linalg.solve(H, Gt.T @ X @ Ft + S_COST.T)  # (1, 3)
    resid = np.abs(Ft.T @ X @ Ft - X - (Ft.T @ X @ Gt + S_COST) @ K + Q_COST).max()
    rho_cl = np.max(np.abs(np.linalg.eigvals(Ft - Gt @ K)))
    if not (resid < 1e-8 * max(1.0, np.abs(X).max()) and H[0, 0] > 0 and rho_cl < 1.0):
        raise ValueError(
            f"no stabilizing ARE solution (residual {resid:.2g}, closed-loop radius {rho_cl:.4f})"
        )
    return K[0]


@POLICIES.register("lqr")
class LQRPolicy(Policy):
    """u = -K x, clipped to feasibility by Policy.act. Deterministic and memoryless; X (..., 3) -> (...).

    Args: lam: penalty on u^2 used to design K (None -> margin * lam_threshold());
          margin: factor above the threshold, used only if lam is None.
    """

    def __init__(self, lam: float | None = None, margin: float = DEFAULT_MARGIN):
        self.lam = margin * lam_threshold() if lam is None else float(lam)
        self.K = lqr_gain(self.lam)  # (3,)

    def propose(self, X, rng):
        return -(np.asarray(X) @ self.K)  # (...)


def lqr_policy(lam: float | None = None, margin: float = DEFAULT_MARGIN) -> LQRPolicy:
    """Convenience constructor, same arguments as LQRPolicy."""
    return LQRPolicy(lam, margin)
