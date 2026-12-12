"""Experiment runners. No UI dependency; return plain dicts consumed by plots.py / app.py.

Cost/reward convention: all algorithms and the learned parameters theta are in COST units. Everything
returned here for display is converted to REWARD (= -cost) at the end of each runner; this is the only
place where the sign flips.

Each experiment reads its own section of the config: cfg.pe (policy evaluation) or cfg.pi (policy
iteration), plus the general part (features, learner, step size, env, init, data). Evaluation start states
come from the section's eval_init (stratified by default, weights summing to 1), NOT from cfg.init (used for
data collection). The dynamics (noise scale of cfg.env) come from comp.step everywhere: data and Monte Carlo.
"""

from __future__ import annotations

from typing import Optional

import warnings

import numpy as np

from config import INITS, POLICIES, build_components, build_learner
from data import collect
from defaults import EVAL_SEED, RATIO_EPS
from env import make_rngs
from mc_eval import MCResult, EvalSet, make_eval_set, q_errors, weighted_mean_se
from pi import PolicyImprover, make_collect_fn


def build_compare(section):
    """Comparison policy built from section.compare (cfg.pe or cfg.pi), or None."""
    return POLICIES.build(section.compare) if section.compare is not None else None


def policy_report(ev: EvalSet, policy, ref_res: Optional[MCResult] = None) -> dict:
    """MC evaluation of `policy` from the start states of `ev` (first input chosen by the policy).

    Returns REWARD units, P = number of start states, w = ev.weights() (sum 1):
        v (P,), se (P,)       discounted reward V(x) and its MC standard error
        clip (P,)             fraction of decisions with u on a bound
        J, J_se               weighted mean reward  sum_p w_p v_p  (the unified performance indicator)
        clip_J                weighted mean clip rate
    and, if ref_res (MCResult of the comparison policy, same EvalSet) is given:
        delta (P,), delta_se (P,)   paired difference  V_policy - V_ref  per start state
        dJ, dJ_se                   weighted mean of delta (> 0: policy better than ref)
        win                         weighted fraction of start states where delta > 0
    Paired = both policies saw the same dynamics noise, so delta_se is much smaller than the
    standard errors of the two values.
    """
    w = ev.weights()
    res = ev.mc(policy, first="policy")
    J, J_se = weighted_mean_se(-res.mean, res.se, w)
    out = dict(
        v=-res.mean,
        se=res.se,
        clip=res.clip,
        J=J,
        J_se=J_se,
        clip_J=float(w @ res.clip),
    )
    if ref_res is not None:
        D = ref_res.G - res.G  # reward difference per rollout (n_mc, P)
        delta, delta_se = D.mean(axis=0), D.std(axis=0, ddof=1) / np.sqrt(D.shape[0])
        dJ, dJ_se = weighted_mean_se(delta, delta_se, w)
        out.update(
            delta=delta,
            delta_se=delta_se,
            dJ=dJ,
            dJ_se=dJ_se,
            win=float(w @ (delta > 0)),
            ref_v=-ref_res.mean,
        )
    return out


def run_policy_evaluation(cfg, mode: Optional[str] = None) -> dict:
    """Collect data with cfg.pe.behavior, fit the learner once, compare with Monte Carlo.

    mode (default cfg.pe.mode):
        "target":   evaluate cfg.pe.target (bootstrap with target(Xn)).
        "behavior": evaluate the behavior policy itself (bootstrap with traj.Un).
    The evaluated policy must not depend on a Q estimate and must be memoryless.
    Returns (REWARD units, P = cfg.pe.eval.n_points):
        ev (EvalSet: stratified start states, weights, groups), theta (d,) [cost parameters],
        q_est (P,), q_mc (P,), se (P,)         Q at the test points (x, u)
        rel_err (P,) = (q_est - q_mc) / |q_mc|  (> 0: reward overestimated)
        metrics: rmse, rel_rmse, max_abs (sign-free), bias (> 0: reward overestimated)
        report: policy_report of the evaluated policy (J, clip rates, paired delta vs cfg.pe.compare)
        ref_name: name of the comparison policy or None
    """
    sec = cfg.pe
    mode = mode or sec.mode
    comp = build_components(cfg)
    behavior = POLICIES.build(sec.behavior)
    ev = make_eval_set(
        sec.eval, INITS.build(sec.eval_init), comp.step
    )  # P stratified (x, u) points
    traj = make_collect_fn(cfg, comp)(
        behavior
    )  # X (T, M, 3), ... (+ Xn2, Un2 if double_sample)

    # bootstrap actions at the next state(s): evaluated policy `pol`
    next_U2 = None
    if mode == "target":
        pol = POLICIES.build(sec.target)
        Xn = traj.Xn.reshape(-1, traj.Xn.shape[-1])  # (T*M, 3)
        next_U = pol.act(Xn, comp.rngs["explore"]).reshape(traj.T, traj.M)
        if (
            traj.double
        ):  # same rule at the second next state x'' (own stream: flag off = unchanged)
            Xn2 = traj.Xn2.reshape(-1, traj.Xn2.shape[-1])  # (T*M, 3)
            next_U2 = pol.act(Xn2, comp.rngs["explore2"]).reshape(traj.T, traj.M)
    elif mode == "behavior":
        pol, next_U = behavior, traj.Un
        if traj.double:  # action the behavior took at x''
            next_U2 = traj.Un2
    else:
        raise ValueError(f"unknown mode '{mode}' (target | behavior)")

    learner = build_learner(cfg, comp)
    kwargs = {}
    if traj.double:
        if getattr(learner, "uses_double_sample", False):
            kwargs["next_U2"] = next_U2
        else:
            warnings.warn(
                f"data has a second next state but {type(learner).__name__} "
                "does not use it: it is ignored"
            )
    theta = learner.fit(traj, next_U, None, **kwargs)  # (d,)

    q_mc_cost, se = ev.q_mc(pol)  # (P,), (P,)
    q_est_cost = comp.phi.q_values(theta, ev.X, ev.U)  # (P,)
    metrics = q_errors(comp.phi, theta, ev.X, ev.U, q_mc_cost)  # computed in cost units
    metrics["bias"] = -metrics["bias"]  # -> reward convention
    q_est, q_mc = -q_est_cost, -q_mc_cost  # -> reward

    ref = build_compare(sec)
    ref_res = ev.mc(ref, first="policy") if ref is not None else None
    report = policy_report(ev, pol, ref_res)
    return dict(
        ev=ev,
        theta=theta,
        q_est=q_est,
        q_mc=q_mc,
        se=se,
        rel_err=(q_est - q_mc) / (np.abs(q_mc) + RATIO_EPS),
        metrics=metrics,
        report=report,
        ref_name=sec.compare.name if sec.compare is not None else None,
    )


def run_policy_iteration(cfg, progress=None) -> dict:
    """Run PolicyImprover, then evaluate the policy of every row by Monte Carlo.

    Rows (n = n_iter + 1), with cfg.pi.first_policy set (the baseline case):
        row 0   : the first policy (e.g. LQR) = baseline of the assessment.
                  thetas[0] is theta0 (zeros) and is NOT the parameter of that policy.
        row 1   : greedy(theta_1), theta_1 = Q^{first policy} fitted on data from the exploration
                  around the first policy (the first improvement)
        row k>=2: greedy(theta_k), theta_k = Q^{row k-1 policy} (usual PI)
    Without first_policy, row 0 is greedy(theta0) (arbitrary tie-break).
    Returns dict (REWARD units; P start states):
        comp, imp, ev, eval_init, thetas (n, d) [cost parameters]
        ret (n, P), se (n, P)       discounted reward from each start state and its MC standard error
        J (n,), J_se (n,)           weighted mean reward per row (unified indicator)
        clip (n, P), clip_J (n,)    clip rate per start state / weighted mean
        and when cfg.pi.compare is set: delta (n, P), delta_se (n, P), dJ (n,), dJ_se (n,), win (n,),
        ref_v (P,), ref_J (float); ref_name (str or None)
    progress: optional callable(fraction in [0, 1]).
    """
    sec = cfg.pi
    comp = build_components(cfg)
    eval_init = INITS.build(sec.eval_init)
    ev = make_eval_set(sec.eval, eval_init, comp.step)

    init_pol = (
        POLICIES.build(sec.first_policy) if sec.first_policy is not None else None
    )
    if init_pol is not None and sec.explore.kind == "greedy":
        warnings.warn(
            "first policy with a greedy behavior: the first data set has no exploration "
            "(u = pi_0(x)), Q(x, u) is not identifiable in u"
        )
    imp = PolicyImprover(
        comp.phi,
        build_learner(cfg, comp),
        make_collect_fn(cfg, comp),
        sec,
        initial_policy=init_pol,
        rngs=comp.rngs,
    )
    res = imp.run()

    ref = build_compare(sec)
    ref_res = (
        ev.mc(ref, first="policy") if ref is not None else None
    )  # computed once, same noise
    reps = []
    for k, th in enumerate(res.thetas):
        # row 0 -> the first policy (baseline) if there is one, else greedy(theta_k)
        reps.append(policy_report(ev, imp.policy(k, th), ref_res))
        if progress:
            progress((k + 1) / len(res.thetas))
    stack = lambda key: np.array([r[key] for r in reps])
    out = dict(
        comp=comp,
        imp=imp,
        ev=ev,
        eval_init=eval_init,
        thetas=res.thetas,
        ret=stack("v"),
        se=stack("se"),
        J=stack("J"),
        J_se=stack("J_se"),
        clip=stack("clip"),
        clip_J=stack("clip_J"),
        ref_name=sec.compare.name if sec.compare is not None else None,
    )
    if ref is not None:
        out.update(
            delta=stack("delta"),
            delta_se=stack("delta_se"),
            dJ=stack("dJ"),
            dJ_se=stack("dJ_se"),
            win=stack("win"),
            ref_v=-ref_res.mean,
            ref_J=float(ev.weights() @ -ref_res.mean),
        )
    return out


def rollout_greedy(
    result: dict, iteration: int, horizon: int, n_traj: int, seed: int = EVAL_SEED
):
    """n_traj trajectories of `horizon` steps under the policy of row `iteration` (row 0 = the first policy
    if there is one), from states drawn by the EVALUATION sampler (stratified, so edges are represented),
    with the same dynamics as the experiment (comp.step).
    Returns data.Trajectories (X (T, n_traj, 3), U (T, n_traj), C (T, n_traj) in COST; plots.py shows -C).
    """
    pol = result["imp"].policy(iteration, result["thetas"][iteration])
    return collect(
        pol,
        horizon,
        n_traj,
        result["eval_init"],
        make_rngs(seed),
        step=result["comp"].step,
    )
