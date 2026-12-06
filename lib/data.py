"""Data collection: simulate M parallel chains for T steps under a behavior policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from env import STATE_DIM, InitSampler, clip_u, cost, model_step, Q_MAX
from defaults import EPISODE_SIZE
from policies import Policy


@dataclass
class Trajectories:
    """T steps of M parallel chains (time-major).

    X   (T, M, 3)  state x_t
    U   (T, M)     feasible input u_t actually applied
    C   (T, M)     stage cost c(x_t, u_t)
    Xn  (T, M, 3)  next state x_{t+1}
    Un  (T, M)     next input u_{t+1} the behavior policy took at Xn (SARSA / traces)
    W   (T, M)     noise realization used for step t (for common random numbers)
    first (T,)     True where X[t] is NOT Xn[t-1] (t = 0 or after a restart):
                   eligibility traces must be reset at these steps
    logb (T, M)    log behavior density of U (only if requested), else None
    """

    X: np.ndarray
    U: np.ndarray
    C: np.ndarray
    Xn: np.ndarray
    Un: np.ndarray
    W: np.ndarray
    first: np.ndarray
    logb: Optional[np.ndarray] = None

    @property
    def T(self) -> int:
        return self.X.shape[0]

    @property
    def M(self) -> int:
        return self.X.shape[1]

    def flatten(self) -> Dict[str, np.ndarray]:
        """Merge (T, M) into one leading axis N = T*M (time-major; chain index fastest).
        Returns {"X": (N,3), "U": (N,), "C": (N,), "Xn": (N,3), "Un": (N,), ...}.
        Use for batch/offline learners (LSTD, FQI), NOT for trace-based online TD."""
        out = {
            "X": self.X.reshape(-1, STATE_DIM),
            "U": self.U.reshape(-1),
            "C": self.C.reshape(-1),
            "Xn": self.Xn.reshape(-1, STATE_DIM),
            "Un": self.Un.reshape(-1),
            "W": self.W.reshape(-1),
        }
        if self.logb is not None:
            out["logb"] = self.logb.reshape(-1)
        return out

    def save(self, path: str) -> None:
        d = dict(
            X=self.X,
            U=self.U,
            C=self.C,
            Xn=self.Xn,
            Un=self.Un,
            W=self.W,
            first=self.first,
        )
        if self.logb is not None:
            d["logb"] = self.logb
        np.savez_compressed(path, **d)

    @classmethod
    def load(cls, path: str) -> "Trajectories":
        z = np.load(path)
        return cls(**{k: z[k] for k in z.files})


def collect(
    policy: Policy,
    T: int,
    M: int,
    init: InitSampler,
    rngs: Dict[str, np.random.Generator],
    restart_every: Optional[int] = EPISODE_SIZE,
    record_logb: bool = False,
) -> Trajectories:
    """Simulate M chains for T steps and record all transitions.

    Args:
        policy: behavior policy (already bound to a Q if it is greedy-based).
        T, M: steps per chain, number of parallel chains.
        init: initial-state sampler, called as init(M, rngs["init"]) -> (M, 3).
        rngs: from env.make_rngs; uses "init", "noise", "explore".
        restart_every: if set, all chains are re-drawn from `init` (and the policy
            reset) every that many steps, to keep coverage of the state space
            broad. None -> one long trajectory per chain.
        record_logb: store policy.log_prob(X, U) in `logb` (needs log_prob).

    The noise W (T, M) is drawn up front from rngs["noise"], so the same seed
    gives the same noise whatever the policy. Un[t] is the action taken at Xn[t];
    it is reused as U[t+1] unless a restart intervenes.
    """
    W = rngs["noise"].standard_normal((T, M))
    r_init, r_exp = rngs["init"], rngs["explore"]

    first = np.zeros(T, dtype=bool)
    first[0] = True
    if restart_every:
        first[::restart_every] = True

    Xs, Us, Cs, Xns, Uns = (
        np.empty((T, M, STATE_DIM)),
        np.empty((T, M)),
        np.empty((T, M)),
        np.empty((T, M, STATE_DIM)),
        np.empty((T, M)),
    )
    logb = np.empty((T, M)) if record_logb else None

    policy.reset(M, r_exp)
    X, U = init(M, r_init), None
    for t in range(T):
        if first[t] and t > 0:
            X = init(M, r_init)  # (M, 3) fresh states
            policy.reset(M, r_exp)
            U = None
        if U is None:
            U = policy.act(X, r_exp)  # (M,)
        Xn = model_step(X, U, W[t])  # (M, 3)
        Un = policy.act(Xn, r_exp)  # (M,)  next action, drawn once per state
        Xs[t], Us[t], Cs[t], Xns[t], Uns[t] = X, U, cost(X, U), Xn, Un
        if record_logb:
            logb[t] = policy.log_prob(X, U)
        X, U = Xn, Un

    at_bound = np.mean(
        (np.abs(Us - (-Xs[..., 0])) < 1e-9) | (np.abs(Us - (Q_MAX - Xs[..., 0])) < 1e-9)
    )
    print(
        f"[collect] X{Xs.shape} U{Us.shape} | q in [{Xs[...,0].min():.0f},{Xs[...,0].max():.0f}] "
        f"| za std={Xs[...,1].std():.2f} | u at bound={at_bound:.1%} | mean cost={Cs.mean():.2f} "
        f"| finite={np.isfinite(Cs).all() and np.isfinite(Xns).all()}"
    )
    return Trajectories(Xs, Us, Cs, Xns, Uns, W, first, logb)
