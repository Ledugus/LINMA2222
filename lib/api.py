"""Programmatic interface: run experiments from a config without the UI and get the results as
DataFrames, dicts and PNG files. This is the same code path the UI uses.

    import sys; sys.path.insert(0, "lib")         # from the repository root
    import api

    cfg = api.load_config("BASELINE")             # built-in name, saved name, path to .json, or a dict
    cfg = api.override(cfg, **{"eval.n_mc": 500, "data.T": 5000})
    res = api.run(cfg, "evaluation")              # or "iteration" (policy iteration)

    res.summary()                  # dict of headline numbers (J, clip rate, Q error, paired delta...)
    res.table()                    # DataFrame, one row per evaluation start state
    res.curve()                    # iteration only: DataFrame, one row per iteration
    res.thetas()                   # learned parameters, one column per feature
    res.save_figures("figures/x")  # PNGs;  res.save("results/x") writes everything

All values returned for display are REWARDS (reward = -cost); the algorithms themselves work in cost.

Policy iteration with pi.start_from_target (default): row 0 of every iteration output is the first
policy (cfg.target, e.g. LQR) = the baseline; row k >= 1 is greedy(theta_k), k = 1 being the first
improvement. See Result.has_baseline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

import features, policies, stepsizes, learners, lqr, configs_examples
import config_io
import experiments
import figures
from config import (
    FEATURES,
    INITS,
    POLICIES,
    ExperimentConfig,
    build_components,
    build_learner,
    config_hash,
    override,
    sweep,
)

ROOT = (
    Path(__file__).resolve().parent.parent
)  # repository root (lib/ is one level down)
CONFIG_DIR = ROOT / "configs"
EXPERIMENTS = ("evaluation", "iteration")
ConfigLike = Union[ExperimentConfig, dict, str, Path]

__all__ = [
    "load_config",
    "save_config",
    "builtin_configs",
    "saved_configs",
    "override",
    "validate",
    "run",
    "run_sweep",
    "summarize",
    "Result",
]


# ----------------------------------------------------------------------------- configs
def builtin_configs() -> Dict[str, ExperimentConfig]:
    """{name: config} of the examples defined in configs_examples.py."""
    return {
        k: v
        for k, v in vars(configs_examples).items()
        if isinstance(v, ExperimentConfig)
    }


def saved_configs(folder=CONFIG_DIR) -> Dict[str, Path]:
    """{name: path} of the .json configs saved in `folder` (default: configs/)."""
    return {p.stem: p for p in config_io.list_saved(Path(folder))}


def load_config(source: ConfigLike) -> ExperimentConfig:
    """Config from: an ExperimentConfig (returned as is), a dict (same layout as the json files), a path
    to a .json file, the name of a config saved in configs/, or the name of a built-in example
    ('BASELINE', or 'built-in / BASELINE' as shown in the UI)."""
    if isinstance(source, ExperimentConfig):
        return source
    if isinstance(source, dict):
        return config_io.from_dict(source)
    if Path(source).is_file():
        return config_io.load(Path(source))
    name = str(source)
    if name.startswith(("built-in", "saved")) and "/" in name:
        name = name.split("/", 1)[1].strip()
    saved, builtin = saved_configs(), builtin_configs()
    if name in saved:
        return config_io.load(saved[name])
    if name in builtin:
        return builtin[name]
    raise KeyError(
        f"unknown config '{source}'. built-in: {sorted(builtin)}; saved: {sorted(saved)}"
    )


def save_config(cfg: ExperimentConfig, path) -> Path:
    """Write cfg as json; a bare name goes to configs/<name>.json. Returns the path."""
    path = Path(path)
    if path.suffix != ".json":
        path = CONFIG_DIR / f"{config_io.safe_name(str(path))}.json"
    config_io.save(cfg, path)
    return path


def validate(cfg: ExperimentConfig, experiment: Optional[str] = None) -> None:
    """Raise if the config cannot run: unknown component, bad parameter, learner/policy construction
    errors (e.g. an LQR penalty below its threshold), fewer start states than strata...
    experiment=None checks the general part only; "evaluation" / "iteration" also check cfg.pe / cfg.pi.
    """
    comp = build_components(cfg)
    build_learner(cfg, comp)
    if experiment is None:
        return
    if experiment not in EXPERIMENTS:
        raise ValueError(
            f"experiment must be None or one of {EXPERIMENTS}, got '{experiment}'"
        )
    sec = cfg.pe if experiment == "evaluation" else cfg.pi
    if experiment == "evaluation":
        POLICIES.build(cfg.pe.target)
        POLICIES.build(cfg.pe.behavior)
    elif cfg.pi.first_policy is not None:
        POLICIES.build(cfg.pi.first_policy)
    INITS.build(sec.eval_init).weights(sec.eval.n_points)
    if sec.compare is not None:
        POLICIES.build(sec.compare)


# ----------------------------------------------------------------------------- running
def run(
    config: ConfigLike,
    experiment: str = "evaluation",
    mode: Optional[str] = None,
    overrides: Optional[dict] = None,
    progress: Optional[Callable[[float], None]] = None,
) -> "Result":
    """Run one experiment.

    experiment: "evaluation": collect data with cfg.behavior, fit the learner once, compare its Q with
                    Monte Carlo (and report the performance J of the evaluated policy);
                "iteration": policy iteration, then Monte Carlo evaluation of every row. With
                    cfg.pi.start_from_target, row 0 is the first policy (cfg.target), the baseline.
    mode (evaluation only, default cfg.pe.mode): "target" evaluates cfg.pe.target with data from
                cfg.pe.behavior; "behavior" evaluates the behavior policy itself (bootstrap with its own action).
    overrides: dotted-path changes applied to the config first, e.g. {"eval.n_mc": 500}.
    progress: optional callable(fraction in [0, 1]) (iteration only).
    """
    if experiment not in EXPERIMENTS:
        raise ValueError(f"experiment must be one of {EXPERIMENTS}, got '{experiment}'")
    cfg = load_config(config)
    print(f"Running policy {experiment} for {cfg.name}")
    if overrides:
        cfg = override(cfg, **overrides)
    validate(cfg, experiment)
    if experiment == "evaluation":
        mode = mode or cfg.pe.mode
        return Result(
            experiment, cfg, experiments.run_policy_evaluation(cfg, mode), mode
        )
    return Result(
        experiment, cfg, experiments.run_policy_iteration(cfg, progress=progress), None
    )


def run_sweep(
    base: ConfigLike,
    grid: Dict[str, list],
    seeds: Iterable[int] = (0,),
    experiment: str = "evaluation",
    mode: Optional[str] = None,
    progress: Optional[Callable[[float], None]] = None,
) -> List["Result"]:
    """Run the Cartesian product of `grid` ({"dotted.path": [values]}) x seeds, e.g.
    run_sweep("BASELINE", {"data.T": [2000, 20000]}, seeds=range(5)). Combine with summarize().
    """
    cfgs = list(sweep(load_config(base), grid, seeds))
    out = []
    for i, c in enumerate(cfgs):
        out.append(run(c, experiment, mode))
        if progress:
            progress((i + 1) / len(cfgs))
    return out


def summarize(results: Iterable["Result"]) -> pd.DataFrame:
    """One row per result (the `summary()` dicts), for comparing runs and sweeps."""
    return pd.DataFrame([r.summary() for r in results])


# ----------------------------------------------------------------------------- results
def _py(v):
    """numpy scalars -> python scalars (json friendly)."""
    return v.item() if isinstance(v, np.generic) else v


@dataclass
class Result:
    """Outcome of api.run.

    kind:   "evaluation" | "iteration"
    config: the ExperimentConfig that was run (after overrides)
    raw:    the dict returned by experiments.run_* (arrays in reward units; see that module)
    mode:   evaluated policy for evaluation runs ("target" | "behavior"), else None
    """

    kind: str
    config: ExperimentConfig
    raw: dict
    mode: Optional[str] = None

    # ---- baseline
    @property
    def has_baseline(self) -> bool:
        """True for an iteration run whose row 0 is the first policy (cfg.pi.first_policy is set):
        row 0 = that policy (baseline), row k >= 1 = greedy(theta_k)."""
        return self.kind == "iteration" and self.config.pi.first_policy is not None

    # ---- numbers
    def summary(self) -> dict:
        """Flat dict of headline numbers.
        J / J_se: weighted mean discounted reward of the evaluated policy (last row for iteration)
        clip_rate: weighted share of decisions with u on a bound
        evaluation: q_rel_rmse, q_rmse, q_bias (>0: reward overestimated), q_max_abs
        iteration: n_iter, baseline (row 0 is the first policy), J_first (= J of row 0, the baseline
            if `baseline`), J_gain (= J last - J first), J_best, best_iteration (0 = row 0)
        with a comparison policy: compare, dJ, dJ_se (paired difference, >0: better), win (share won)
        """
        r, cfg = self.raw, self.config
        out = dict(
            name=cfg.name,
            experiment=self.kind,
            config_hash=config_hash(cfg, self.kind),
            seed=cfg.seed,
        )
        if self.kind == "evaluation":
            rep, m = r["report"], r["metrics"]
            out.update(
                mode=self.mode,
                J=rep["J"],
                J_se=rep["J_se"],
                clip_rate=rep["clip_J"],
                q_rel_rmse=m["rel_rmse"],
                q_rmse=m["rmse"],
                q_bias=m["bias"],
                q_max_abs=m["max_abs"],
            )
            cmp = rep
        else:
            J = r["J"]
            out.update(
                n_iter=len(J) - 1,
                baseline=self.has_baseline,
                J_first=J[0],
                J=J[-1],
                J_se=r["J_se"][-1],
                J_gain=J[-1] - J[0],
                J_best=J.max(),
                best_iteration=int(J.argmax()),
                clip_rate=r["clip_J"][-1],
            )
            cmp = {k: r[k][-1] for k in ("dJ", "dJ_se", "win") if k in r}
        if "dJ" in cmp:
            out.update(
                compare=r["ref_name"], dJ=cmp["dJ"], dJ_se=cmp["dJ_se"], win=cmp["win"]
            )
        return {k: _py(v) for k, v in out.items()}

    def table(self, iteration: Optional[int] = None) -> pd.DataFrame:
        """One row per evaluation start state (iteration results: the chosen row, default last;
        row 0 is the baseline policy if the run started from the target, else greedy(theta_0)).
        Columns: q, za, zu, [u (Q eval)], weight, stratum labels, [Q est, Q MC, Q MC se, Q rel. error %
        (evaluation only)], V policy (reward), V se, clip rate %, and with a comparison policy
        V <name>, Δ paired, Δ se. See the README for what each column means."""
        r, ev = self.raw, self.raw["ev"]
        tbl = {"q": ev.X[:, 0], "za": ev.X[:, 1], "zu": ev.X[:, 2]}
        if self.kind == "evaluation":
            tbl["u (Q eval)"] = ev.U
        tbl["weight"] = ev.weights()
        tbl.update(ev.groups)
        if self.kind == "evaluation":
            tbl.update(
                {
                    "Q est (reward)": r["q_est"],
                    "Q MC (reward)": r["q_mc"],
                    "Q MC se": r["se"],
                    "Q rel. error %": 100 * r["rel_err"],
                }
            )
        rep = figures.state_report(self.kind, r, iteration)
        tbl.update(
            {
                "V policy (reward)": rep["v"],
                "V se": rep["se"],
                "clip rate %": 100 * rep["clip"],
            }
        )
        if "delta" in rep:
            tbl.update(
                {
                    f"V {r['ref_name']}": rep["ref_v"],
                    "Δ paired": rep["delta"],
                    "Δ se": rep["delta_se"],
                }
            )
        return pd.DataFrame(tbl)

    def curve(self) -> pd.DataFrame:
        """Iteration only: one row per row of the run with a `policy` label (row 0 = the baseline
        policy if the run started from the target, else greedy(theta_0)), J, J_se, clip_rate and,
        with a comparison policy, dJ, dJ_se, win."""
        if self.kind != "iteration":
            raise ValueError("curve() is only available for iteration results")
        r = self.raw
        n = len(r["J"])
        first = (
            f"baseline ({self.config.pi.first_policy.name})"
            if self.has_baseline
            else "greedy(theta_0)"
        )
        d = {"policy": [first] + [f"greedy(theta_{k})" for k in range(1, n)]}
        d.update({"J": r["J"], "J_se": r["J_se"], "clip_rate": r["clip_J"]})
        for k in ("dJ", "dJ_se", "win"):
            if k in r:
                d[k] = r[k]
        return pd.DataFrame(d).rename_axis("iteration")

    def thetas(self) -> pd.DataFrame:
        """Learned parameters theta (COST convention: Q_cost = theta . phi), one column per feature;
        one row (evaluation) or one row per row of the run (iteration). With a baseline, row 0 is NaN
        (theta_0 = 0 is not a parameter of the baseline policy) and row 1 is Q^baseline.
        """
        th = np.atleast_2d(
            self.raw["theta"] if self.kind == "evaluation" else self.raw["thetas"]
        )
        names = FEATURES.build(self.config.features).names
        cols = names if len(names) == th.shape[1] else list(range(th.shape[1]))
        df = pd.DataFrame(th, columns=cols).rename_axis("iteration")
        if self.has_baseline:
            df.iloc[0] = np.nan
        return df

    # ---- plots
    def plots(self) -> List[str]:
        """Ids of the plots available for this result."""
        return figures.available(self.kind, self.raw)

    def figure(
        self,
        plot_id: str,
        iteration: Optional[int] = None,
        n_steps: int = 200,
        n_traj: int = 5,
    ):
        """One matplotlib Figure (see figures.make_figure). Close it with matplotlib.pyplot.close."""
        return figures.make_figure(
            self.kind, plot_id, self.raw, iteration, n_steps, n_traj
        )

    def save_figures(
        self,
        folder=None,
        plots: Optional[Sequence[str]] = None,
        iteration: Optional[int] = None,
        dpi: int = 150,
        n_steps: int = 200,
        n_traj: int = 5,
    ) -> List[Path]:
        """Write PNGs (default: all available plots) into `folder` (default figures/<name>/). Returns paths."""
        folder = (
            ROOT / "figures" / config_io.safe_name(self.config.name)
            if folder is None
            else folder
        )
        return figures.save_figures(
            self.kind, self.raw, folder, plots, iteration, dpi, n_steps, n_traj
        )

    def save(self, folder=None, dpi: int = 150) -> Path:
        """Write config.json, summary.json, table.csv, thetas.csv, curve.csv (iteration) and figures/*.png
        into `folder` (default results/<name>/). Returns the folder."""
        folder = (
            ROOT / "results" / config_io.safe_name(self.config.name)
            if folder is None
            else Path(folder)
        )
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.json").write_text(config_io.dumps(self.config))
        (folder / "summary.json").write_text(json.dumps(self.summary(), indent=2))
        self.table().to_csv(folder / "table.csv", index=False)
        self.thetas().to_csv(folder / "thetas.csv")
        if self.kind == "iteration":
            self.curve().to_csv(folder / "curve.csv")
        self.save_figures(folder / "figures", dpi=dpi)
        return folder
