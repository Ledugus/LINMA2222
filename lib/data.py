"""Data collection: simulate M parallel chains for T steps under a behavior policy.

With double_sample=True, every transition (x_t, u_t) is simulated TWICE with independent noise
(possible because the simulator can be reset to any state): x'_{t+1} follows the actual trajectory,
x''_{t+1} is an additional sample from the same conditional law, never followed.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from env import InitSampler, Q_MAX, clip_u, cost, model_step
from policies import Policy


@dataclass
class Trajectories:
    """T steps of M parallel chains (time-major).

    X   (T, M, 3)  state x_t
    U   (T, M)     feasible input u_t actually applied
    C   (T, M)     stage cost c(x_t, u_t)
    Xn  (T, M, 3)  next state x'_{t+1}: the one the chain follows (so X[t+1] = Xn[t] without restart)
    Un  (T, M)     next input u_{t+1} the behavior policy took at Xn (SARSA / traces)
    W   (T, M)     noise realization used for Xn (for common random numbers)
    first (T,)     True where X[t] is NOT Xn[t-1] (t = 0 or after a restart):
                   eligibility traces must be reset at these steps
    logb (T, M)    log behavior density of U (only if requested), else None

    Only with double_sample=True (else None):
    Xn2 (T, M, 3)  second next state x''_{t+1} = model_step(x_t, u_t, W2): independent of Xn given (x_t, u_t)
    Un2 (T, M)     input the behavior policy takes at Xn2 (on-policy bootstrap action for x'')
    W2  (T, M)     noise realization used for Xn2 (independent of W)
    """

    X: np.ndarray
    U: np.ndarray
    C: np.ndarray
    Xn: np.ndarray
    Un: np.ndarray
    W: np.ndarray
    first: np.ndarray
    logb: Optional[np.ndarray] = None
    Xn2: Optional[np.ndarray] = None
    Un2: Optional[np.ndarray] = None
    W2: Optional[np.ndarray] = None

    @property
    def T(self) -> int:
        return self.X.shape[0]

    @property
    def M(self) -> int:
        return self.X.shape[1]

    @property
    def double(self) -> bool:
        """True if the second next state x'' was recorded."""
        return self.Xn2 is not None

    def second(self) -> "Trajectories":
        """The same (x_t, u_t, c_t) paired with the SECOND next state: Xn <- Xn2, Un <- Un2, W <- W2.

        Use it to feed x'' to a batch learner (LSTD, BRM) as an ordinary data set, e.g. next_U2 =
        selector(traj.second().Xn) for the greedy bootstrap, or traj.second().Un on-policy.
        Batch learners only: Xn2 is not the successor of the next row, so sequential learners
        (TD(lambda), Q(lambda)) must NOT be run on it.
        """
        if not self.double:
            raise ValueError(
                "no second next state: collect(..., double_sample=True) first"
            )
        return Trajectories(
            self.X, self.U, self.C, self.Xn2, self.Un2, self.W2, self.first, self.logb
        )

    def flatten(self) -> Dict[str, np.ndarray]:
        """Merge (T, M) into one leading axis N = T*M (time-major; chain index fastest).
        Returns {"X": (N,3), "U": (N,), "C": (N,), "Xn": (N,3), "Un": (N,), "W": (N,)} plus "logb" and
        "Xn2": (N,3), "Un2": (N,), "W2": (N,) when present.
        Use for batch/offline learners (LSTD, BRM, FQI), NOT for trace-based online TD.
        """
        out = {
            "X": self.X.reshape(-1, 3),
            "U": self.U.reshape(-1),
            "C": self.C.reshape(-1),
            "Xn": self.Xn.reshape(-1, 3),
            "Un": self.Un.reshape(-1),
            "W": self.W.reshape(-1),
        }
        if self.logb is not None:
            out["logb"] = self.logb.reshape(-1)
        if self.double:
            out.update(
                Xn2=self.Xn2.reshape(-1, 3),
                Un2=self.Un2.reshape(-1),
                W2=self.W2.reshape(-1),
            )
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
        for name in ("logb", "Xn2", "Un2", "W2"):
            if getattr(self, name) is not None:
                d[name] = getattr(self, name)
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
    restart_every: Optional[int] = None,
    record_logb: bool = False,
    double_sample: bool = False,
) -> Trajectories:
    """Simulate M chains for T steps and record all transitions.

    Args:
        policy: behavior policy (already bound to a Q if it is greedy-based).
        T, M: steps per chain, number of parallel chains.
        init: initial-state sampler, called as init(M, rngs["init"]) -> (M, 3).
        rngs: from env.make_rngs; uses "init", "noise", "explore" and, if double_sample,
            "noise2" and "explore2".
        restart_every: if set, all chains are re-drawn from `init` (and the policy
            reset) every that many steps, to keep coverage of the state space
            broad. None -> one long trajectory per chain.
        record_logb: store policy.log_prob(X, U) in `logb` (needs log_prob).
        double_sample: at every step also simulate (x_t, u_t) a second time with independent noise
            and record the result in Xn2 / Un2 / W2. The chain keeps following Xn; Xn2 is only recorded.

    The noise W (T, M) is drawn up front from rngs["noise"], so the same seed gives the same noise
    whatever the policy. Un[t] is the action taken at Xn[t]; it is reused as U[t+1] unless a restart
    intervenes. The second sample uses its own streams ("noise2", "explore2") and its own COPY of the
    policy, so switching double_sample on or off leaves X, U, C, Xn, Un, W unchanged bit for bit, also
    for stateful policies (a copy's internal state, e.g. correlated noise, evolves on its own, so for
    those Un2 is only an approximation of an on-policy next action).
    """
    W = rngs["noise"].standard_normal((T, M))
    r_init, r_exp = rngs["init"], rngs["explore"]
    if double_sample:
        W2 = rngs["noise2"].standard_normal((T, M))
        r_exp2 = rngs["explore2"]
        policy2 = copy.deepcopy(
            policy
        )  # acting at x'' must not touch the policy's own state
        Xn2s, Un2s = np.empty((T, M, 3)), np.empty((T, M))

    first = np.zeros(T, dtype=bool)
    first[0] = True
    if restart_every:
        first[::restart_every] = True

    Xs, Us, Cs, Xns, Uns = (
        np.empty((T, M, 3)),
        np.empty((T, M)),
        np.empty((T, M)),
        np.empty((T, M, 3)),
        np.empty((T, M)),
    )
    logb = np.empty((T, M)) if record_logb else None

    policy.reset(M, r_exp)
    if double_sample:
        policy2.reset(M, r_exp2)
    X, U = init(M, r_init), None
    for t in range(T):
        if first[t] and t > 0:
            X = init(M, r_init)  # (M, 3) fresh states
            policy.reset(M, r_exp)
            if double_sample:
                policy2.reset(M, r_exp2)
            U = None
        if U is None:
            U = policy.act(X, r_exp)  # (M,)
        Xn = model_step(X, U, W[t])  # (M, 3) x': the chain follows this one
        Un = policy.act(Xn, r_exp)  # (M,)  next action, drawn once per state
        if double_sample:
            Xn2s[t] = model_step(
                X, U, W2[t]
            )  # (M, 3) x'': same (x, u), independent noise, not followed
            Un2s[t] = policy2.act(Xn2s[t], r_exp2)
        Xs[t], Us[t], Cs[t], Xns[t], Uns[t] = X, U, cost(X, U), Xn, Un
        if record_logb:
            logb[t] = policy.log_prob(X, U)
        X, U = Xn, Un

    if double_sample:
        print("double_sampling")
        return Trajectories(Xs, Us, Cs, Xns, Uns, W, first, logb, Xn2s, Un2s, W2)
    print("simple sampling")
    return Trajectories(Xs, Us, Cs, Xns, Uns, W, first, logb)
