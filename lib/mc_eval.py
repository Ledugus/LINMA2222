"""Monte Carlo evaluation of policies at fixed start states, in COST units (reward conversion happens
in experiments.py).

Q^pi(x, u) = E[ sum_t RHO^t c(x_t, u_t) ],  u_0 = u, u_t = pi(x_t) for t >= 1  (U given), or
V^pi(x)    = Q^pi(x, pi(x))                                                      (U = None),
estimated by n_mc rollouts of `horizon` steps (truncation bias <= RHO^horizon * tail cost).

Besides the mean, every call returns the per-rollout discounted returns G (n_mc, P), which makes paired
comparisons of two policies possible (same dynamics noise), and the clip rate: the fraction of the
policy's decisions where the input ends on a feasibility bound (clipped, or saturating by itself).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable

import numpy as np

from defaults import BOUND_TOL, RATIO_EPS, STREAM, RHO
from env import InitSampler, Q_MAX, clip_u, cost, model_step
from policies import Policy


@dataclass
class MCResult:
    """P = number of start states, n_mc = rollouts per state (all in COST units).

    mean (P,)      mean discounted cost
    se   (P,)      standard error of `mean`
    G    (n_mc, P) discounted cost of every rollout (rollout m of state p used noise stream (m, p))
    clip (P,)      fraction of the policy's decisions with u on a bound, in [0, 1]
    """

    mean: np.ndarray
    se: np.ndarray
    G: np.ndarray
    clip: np.ndarray


def _on_bound(X: np.ndarray, U: np.ndarray) -> np.ndarray:
    """True where u sits on the boundary of [-q, Q_MAX - q]. X (K, 3), U (K,) -> (K,) bool."""
    q = X[..., 0]
    return np.minimum(U + q, Q_MAX - q - U) <= BOUND_TOL


def mc_q_full(
    policy: Policy,
    X: np.ndarray,
    U: Optional[np.ndarray],
    n_mc: int,
    horizon: int,
    rng: np.random.Generator,
    policy_rng: Optional[np.random.Generator] = None,
    rho: float = RHO,
    step=model_step,
) -> MCResult:
    """MC rollouts of `policy` from P start states.

    Args:
        policy: evaluated policy (bound to its Q if greedy-based). Stateful policies are reset with
            K = n_mc * P chains.
        X: (P, 3) start states.
        U: (P,) first inputs (clipped to feasibility; not counted as policy decisions), or None to let
            the policy choose the first input too (value V^pi, first decision counted).
        n_mc, horizon: rollouts per state, simulated steps.
        rng: dynamics noise. policy_rng: randomness of the policy (default: rng). Keeping them separate
            makes the dynamics noise identical across policies (common random numbers).
    """
    X = np.asarray(X, float)
    P = X.shape[0]
    K = n_mc * P
    pr = policy_rng if policy_rng is not None else rng
    Xk = np.tile(X, (n_mc, 1))  # (K, 3), index = m * P + p
    policy.reset(K, pr)
    clips = np.zeros(K)
    n_dec = horizon - 1
    if U is None:
        Uk = policy.act(Xk, pr)  # (K,)
        clips += _on_bound(Xk, Uk)
        n_dec += 1
    else:
        Uk = clip_u(Xk, np.tile(np.asarray(U, float), n_mc))
    total, disc = np.zeros(K), 1.0
    for t in range(horizon):
        total += disc * cost(Xk, Uk)
        disc *= rho
        if t == horizon - 1:
            break
        Xk = step(Xk, Uk, rng.standard_normal(K))
        Uk = policy.act(Xk, pr)
        clips += _on_bound(Xk, Uk)
    G = total.reshape(n_mc, P)
    clip = clips.reshape(n_mc, P).mean(axis=0) / max(n_dec, 1)
    return MCResult(G.mean(axis=0), G.std(axis=0, ddof=1) / np.sqrt(n_mc), G, clip)


def mc_q(
    policy,
    X,
    U,
    n_mc,
    horizon,
    rng,
    policy_rng=None,
    rho: float = RHO,
    step=model_step,
) -> Tuple[np.ndarray, np.ndarray]:
    """(mean (P,), standard error (P,)) of Q^policy at (X, U); see mc_q_full."""
    r = mc_q_full(policy, X, U, n_mc, horizon, rng, policy_rng, rho, step)
    return r.mean, r.se


def weighted_mean_se(
    values: np.ndarray, ses: np.ndarray, w: np.ndarray
) -> Tuple[float, float]:
    """Weighted mean sum_p w_p v_p and its MC standard error sqrt(sum_p w_p^2 se_p^2) (independent
    states, fixed weights summing to 1)."""
    return float(w @ values), float(np.sqrt(np.sum(w**2 * ses**2)))


@dataclass
class EvalSet:
    """Fixed test states + fixed MC noise (identical for every call, run and policy).

    X (P, 3) start states, U (P,) first inputs for Q evaluation, n_mc, horizon, seed: MC settings.
    w (P,): weights of the start states under the target distribution nu (sum to 1; None = equal).
    groups: {name: P labels}, e.g. the stratum of each state (for tables).
    The noise streams are re-created at each call, so two policies evaluated on the same EvalSet see
    identical dynamics noise (common random numbers) -> paired differences have small variance.
    """

    X: np.ndarray
    U: np.ndarray
    n_mc: int
    horizon: int
    seed: int
    w: Optional[np.ndarray] = None
    groups: Dict[str, List[str]] = field(default_factory=dict)
    step: Callable = model_step

    def weights(self) -> np.ndarray:
        return np.full(len(self.X), 1.0 / len(self.X)) if self.w is None else self.w

    def mc(self, policy: Policy, first: str = "given", rho: float = RHO) -> MCResult:
        """first = "given": Q^policy at (X, U). first = "policy": V^policy at X."""
        r_dyn = np.random.default_rng([self.seed, STREAM["dyn_noise"]])
        r_pol = np.random.default_rng([self.seed, STREAM["policy"]])
        U = self.U if first == "given" else None
        return mc_q_full(
            policy, self.X, U, self.n_mc, self.horizon, r_dyn, r_pol, rho, self.step
        )

    def q_mc(self, policy: Policy, rho: float = RHO) -> Tuple[np.ndarray, np.ndarray]:
        """(mean (P,), se (P,)) of Q^policy at the test points (X, U)."""
        r = self.mc(policy, "given", rho)
        return r.mean, r.se

    def value_mc(
        self, policy: Policy, rho: float = RHO
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Same with u_0 = policy(x): discounted cost V^policy(x) of the policy itself."""
        r = self.mc(policy, "policy", rho)
        return r.mean, r.se


def make_eval_set(eval_cfg, init: InitSampler, step=model_step) -> EvalSet:
    """Test set from EvalConfig: states ~ init (use the EVALUATION sampler, e.g. cfg.eval_init),
    inputs ~ Uniform feasible, all from eval_cfg.seed. Weights and groups come from the sampler.
    """
    rng = np.random.default_rng([eval_cfg.seed, STREAM["points"]])
    X = init(eval_cfg.n_points, rng)  # (P, 3)
    lo = -X[:, 0]
    U = rng.uniform(lo, lo + Q_MAX)  # (P,)
    return EvalSet(
        X,
        U,
        eval_cfg.n_mc,
        eval_cfg.horizon,
        eval_cfg.seed,
        init.weights(eval_cfg.n_points),
        init.groups(eval_cfg.n_points),
        step=step,
    )


def q_errors(phi, theta, X, U, q_ref) -> Dict[str, float]:
    """Compare Q_theta = phi(x,u).theta with reference values q_ref (P,) (e.g. MC).
    Returns rmse, rel_rmse (rmse / rms of q_ref), max_abs, bias (mean error)."""
    err = phi.q_values(theta, X, U) - q_ref
    rmse = float(np.sqrt(np.mean(err**2)))
    return {
        "rmse": rmse,
        "rel_rmse": rmse / float(np.sqrt(np.mean(q_ref**2)) + RATIO_EPS),
        "max_abs": float(np.max(np.abs(err))),
        "bias": float(np.mean(err)),
    }
