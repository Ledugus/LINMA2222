"""Figure registry shared by the UI and the API: which plots exist, how to build them, how to save them.

kind is "evaluation" or "iteration" (the two experiments of experiments.py); `result` is the raw dict
returned by experiments.run_policy_evaluation / run_policy_iteration (reward units).

    available(kind, result)                 -> plot ids that can be drawn for this result
    make_figure(kind, id, result, ...)      -> matplotlib Figure
    fig_to_png(fig, dpi)                    -> PNG bytes (used by the UI download button)
    save_figures(kind, result, folder, ...) -> list of PNG paths written
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt

import config_io
import experiments as ex
import plots

PLOTS: Dict[str, Dict[str, str]] = {                       # kind -> {plot id: title}
    "evaluation": {
        "q_vs_mc": "Q values vs Monte Carlo",
        "rel_error": "Relative error",
        "per_state": "Per start state",
    },
    "iteration": {
        "returns": "Mean return per iteration",
        "delta": "Paired Δ vs comparison",
        "clip": "Clip rate per iteration",
        "per_state": "Per start state",
        "trajectories": "Trajectories",
    },
}
ITERATION_DEPENDENT = {"per_state", "trajectories"}        # iteration plots that show ONE iterate


def available(kind: str, result: dict) -> List[str]:
    """Plot ids that can be drawn for this result ('delta' needs a comparison policy)."""
    ids = list(PLOTS[kind])
    if kind == "iteration" and "dJ" not in result:
        ids.remove("delta")
    return ids


def resolve_iteration(kind: str, result: dict, iteration: Optional[int]) -> Optional[int]:
    """Iteration index to show (None -> last iterate); None for evaluation results."""
    if kind != "iteration":
        return None
    n = len(result["thetas"])
    it = n - 1 if iteration is None else int(iteration)
    if not 0 <= it < n:
        raise ValueError(f"iteration must be in [0, {n - 1}], got {it}")
    return it


def state_report(kind: str, result: dict, iteration: Optional[int] = None) -> dict:
    """Per-start-state dict for plots.plot_start_states: v, se, clip, J and, with a comparison policy,
    delta, delta_se, ref_v (all (P,) arrays except J)."""
    if kind == "evaluation":
        return result["report"]
    it = resolve_iteration(kind, result, iteration)
    rep = dict(v=result["ret"][it], se=result["se"][it], clip=result["clip"][it], J=result["J"][it])
    if "delta" in result:
        rep.update(delta=result["delta"][it], delta_se=result["delta_se"][it], ref_v=result["ref_v"])
    return rep


def make_figure(kind: str, plot_id: str, result: dict, iteration: Optional[int] = None,
                n_steps: int = 200, n_traj: int = 5):
    """Build one figure.

    iteration: iterate shown by 'per_state' and 'trajectories' (None -> last); ignored elsewhere.
    n_steps, n_traj: length and number of simulated trajectories for 'trajectories'.
    The caller owns the figure (close it with matplotlib.pyplot.close when done).
    """
    if plot_id not in PLOTS[kind]:
        raise KeyError(f"unknown plot '{plot_id}' for '{kind}'; choose from {list(PLOTS[kind])}")
    if plot_id == "delta" and "dJ" not in result:
        raise ValueError("the 'delta' plot needs a comparison policy (config field `compare`)")
    it = resolve_iteration(kind, result, iteration)
    if kind == "evaluation":
        if plot_id == "q_vs_mc":
            return plots.plot_pe_values(result)
        if plot_id == "rel_error":
            return plots.plot_pe_error(result)
        return plots.plot_start_states(result["report"], result["ev"], result["ref_name"])
    if plot_id == "returns":
        return plots.plot_pi_returns(result)
    if plot_id == "delta":
        return plots.plot_pi_delta(result)
    if plot_id == "clip":
        return plots.plot_pi_clip(result)
    if plot_id == "per_state":
        return plots.plot_start_states(state_report(kind, result, it), result["ev"], result["ref_name"])
    return plots.plot_trajectories(ex.rollout_greedy(result, it, int(n_steps), int(n_traj)))


def fig_to_png(fig, dpi: int = 150) -> bytes:
    """PNG bytes of a figure (tight bounding box)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    return buf.getvalue()


def file_name(kind: str, plot_id: str, iteration: Optional[int] = None, name: str = "") -> str:
    """File name '<name>_<plot id>[_iter<k>].png' (name sanitized; iteration only where it matters)."""
    stem = plot_id
    if kind == "iteration" and plot_id in ITERATION_DEPENDENT and iteration is not None:
        stem += f"_iter{iteration}"
    prefix = config_io.safe_name(name).strip("_")
    return f"{prefix}_{stem}.png" if prefix else f"{stem}.png"


def save_figures(kind: str, result: dict, folder, ids: Optional[Sequence[str]] = None,
                 iteration: Optional[int] = None, dpi: int = 150, n_steps: int = 200,
                 n_traj: int = 5, name: str = "") -> List[Path]:
    """Write one PNG per plot id (default: all available) into `folder` (created if needed).
    Returns the paths. Figures are closed after saving."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    it = resolve_iteration(kind, result, iteration)
    paths = []
    for pid in (available(kind, result) if ids is None else list(ids)):
        fig = make_figure(kind, pid, result, it, n_steps, n_traj)
        path = folder / file_name(kind, pid, it, name)
        path.write_bytes(fig_to_png(fig, dpi))
        plt.close(fig)
        paths.append(path)
    return paths
