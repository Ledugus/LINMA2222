"""Matplotlib figures, all in reward units (return Figure; the caller displays / closes it)."""

import matplotlib.pyplot as plt
import numpy as np

from env import Q_MAX


# ----------------------------------------------------------------------------- policy evaluation
def plot_pe_values(r):
    """Estimated Q vs Monte Carlo Q (with +-2 standard errors) at each evaluation point (reward)."""
    i = np.arange(len(r["q_est"]))
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.errorbar(
        i, r["q_mc"], yerr=2 * r["se"], fmt="o", capsize=3, label="Monte Carlo (±2 se)"
    )
    ax.plot(i, r["q_est"], "x", ms=9, label="estimated")
    ax.set(xlabel="evaluation point", ylabel="Q (discounted reward)", xticks=i)
    ax.legend()
    ax.grid(alpha=0.3)
    return fig


def plot_pe_error(r):
    """Relative error (Q_est - Q_mc) / |Q_mc| in % per evaluation point."""
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(np.arange(len(r["rel_err"])), 100 * r["rel_err"])
    ax.axhline(0, color="k", lw=0.8)
    ax.set(
        xlabel="evaluation point",
        ylabel="relative error (%)\n(>0: reward overestimated)",
    )
    ax.grid(alpha=0.3)
    return fig


def plot_start_states(rep, ev, ref_name=None):
    """Per start state (sorted by q0): discounted reward with the weighted mean J, clip rate, and (if
    a comparison policy was used) the paired difference delta = V_policy - V_ref with +-2 se.

    rep: dict with v, se, clip, J and optionally delta, delta_se, ref_v (see experiments.policy_report).
    ev: EvalSet (start states X (P, 3)).
    """
    o = np.argsort(ev.X[:, 0])
    x = np.arange(len(o))
    has_d = "delta" in rep
    fig, axes = plt.subplots(
        3 if has_d else 2, 1, figsize=(8, 8 if has_d else 5.5), sharex=True
    )
    ax = axes[0]
    ax.bar(
        x,
        rep["v"][o],
        yerr=2 * rep["se"][o],
        capsize=2,
        alpha=0.85,
        label="policy (±2 se)",
    )
    if has_d:
        ax.plot(x, rep["ref_v"][o], "k_", ms=12, mew=2, label=ref_name or "reference")
    ax.axhline(rep["J"], color="C3", ls="--", label=f"weighted mean J = {rep['J']:.4g}")
    ax.set_ylabel("discounted reward")
    ax.legend(fontsize=8)
    axes[1].bar(x, 100 * rep["clip"][o], color="C1")
    axes[1].set(ylabel="clip rate (%)", ylim=(0, 100))
    if has_d:
        d = rep["delta"][o]
        axes[2].bar(
            x,
            d,
            yerr=2 * rep["delta_se"][o],
            capsize=2,
            color=np.where(d > 0, "C2", "C3"),
        )
        axes[2].axhline(0, color="k", lw=0.8)
        axes[2].set_ylabel(
            f"Δ reward vs\n{ref_name or 'reference'}\n(>0: policy better)"
        )
    for a in axes:
        a.grid(alpha=0.3)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([f"{q:.0f}" for q in ev.X[o, 0]], rotation=90, fontsize=7)
    axes[-1].set_xlabel("start state, sorted by q0")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- policy iteration
def plot_pi_returns(r):
    """Weighted mean discounted reward J of the greedy policy per iteration (thin lines: each start
    state; band: ±2 se of J; dashed line: comparison policy if any)."""
    ret = r["ret"]  # (n_iter + 1, P)
    it = np.arange(ret.shape[0])
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(it, ret, color="gray", alpha=0.3, lw=1)
    ax.plot(it, r["J"], "o-", lw=2, label="J: weighted mean over start states")
    ax.fill_between(
        it,
        r["J"] - 2 * r["J_se"],
        r["J"] + 2 * r["J_se"],
        alpha=0.25,
        label="±2 se (Monte Carlo)",
    )
    if "ref_J" in r:
        ax.axhline(
            r["ref_J"],
            color="k",
            ls="--",
            label=f"{r['ref_name']} (J = {r['ref_J']:.4g})",
        )
    ax.set(xlabel="policy iteration", ylabel="discounted reward", xticks=it)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    return fig


def plot_pi_delta(r):
    """Paired difference dJ = J_policy - J_ref per iteration (band ±2 se), and fraction of start
    states (weighted) where the policy beats the reference."""
    it = np.arange(len(r["dJ"]))
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(it, r["dJ"], "o-", lw=2, label="ΔJ (paired)")
    ax.fill_between(
        it,
        r["dJ"] - 2 * r["dJ_se"],
        r["dJ"] + 2 * r["dJ_se"],
        alpha=0.25,
        label="±2 se",
    )
    ax.axhline(0, color="k", lw=0.8)
    ax.set(
        xlabel="policy iteration",
        ylabel=f"ΔJ vs {r['ref_name']}\n(>0: policy better)",
        xticks=it,
    )
    ax2 = ax.twinx()
    ax2.plot(it, 100 * r["win"], "s:", color="C2", label="start states won (%)")
    ax2.set(ylabel="start states won (%)", ylim=(0, 100))
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8)
    ax.grid(alpha=0.3)
    return fig


def plot_pi_clip(r):
    """Clip rate of the greedy policy per iteration (thin lines: each start state, bold: weighted mean)."""
    it = np.arange(r["clip"].shape[0])
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(it, 100 * r["clip"], color="gray", alpha=0.3, lw=1)
    ax.plot(it, 100 * r["clip_J"], "o-", color="C1", lw=2, label="weighted mean")
    ax.set(xlabel="policy iteration", ylabel="clip rate (%)", ylim=(0, 100), xticks=it)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    return fig


def plot_trajectories(traj):
    """Position q = x[0], reward per step and control u over time. All chains faint, chain 0 bold."""
    t = np.arange(traj.T)
    series = [
        (traj.X[..., 0], "q = x[0]"),
        (-traj.C, "reward per step"),
        (traj.U, "u  (>0 buy, <0 sell)"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(7, 7), sharex=True)
    for ax, (y, lab) in zip(axes, series):
        ax.plot(t, y, alpha=0.35, lw=1)
        ax.plot(t, y[:, 0], color="k", lw=1.8)
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axes[0].axhline(0, color="r", lw=0.8, ls="--")
    axes[0].axhline(Q_MAX, color="r", lw=0.8, ls="--")
    axes[2].axhline(0, color="k", lw=0.8)
    axes[2].set_xlabel("step")
    return fig
