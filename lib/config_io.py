"""ExperimentConfig <-> JSON files. Nested ComponentSpecs inside `params` are written as
{"name": ..., "params": {...}} and restored recursively. Nested dataclasses (pe, pi, pi.explore,
pi.eval, ...) are rebuilt from the type hints, so a new section needs no change here.

Files carry "schema": 2. Older files (no "schema", flat layout with target / behavior / compare /
eval / eval_init at the top level) are migrated on load, see migrate()."""

import dataclasses
import json
import re
import typing
from pathlib import Path
from typing import List

from config import ComponentSpec, ExperimentConfig

SCHEMA = 2


def _spec(d):
    """dict -> ComponentSpec (recursive); None and other values pass through."""
    if isinstance(d, dict) and set(d) == {"name", "params"}:
        return ComponentSpec(d["name"], {k: _spec(v) for k, v in d["params"].items()})
    if isinstance(d, dict):
        return {k: _spec(v) for k, v in d.items()}
    return d


def _convert(tp, v):
    """Value v (from json) -> value of type tp."""
    if v is None:
        return None
    if tp is ComponentSpec:
        return _spec(v)
    if typing.get_origin(tp) is typing.Union:  # Optional[X]
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        return _convert(args[0], v)
    if dataclasses.is_dataclass(tp) and isinstance(v, dict):
        return _build(tp, v)
    return v


def _build(cls, d: dict):
    """Dataclass from a dict; missing keys take the defaults, unknown keys are ignored."""
    hints = typing.get_type_hints(cls)
    kw = {
        f.name: _convert(hints[f.name], d[f.name])
        for f in dataclasses.fields(cls)
        if f.name in d
    }
    return cls(**kw)


# ----------------------------------------------------------------------------- migration
def migrate(d: dict) -> dict:
    """Schema-1 dict (flat) -> schema-2 dict. Mapping:
    target, behavior, compare -> pe;  eval, eval_init -> pe AND pi (same start states / MC settings);
    old pi.* -> pi (pi.data -> pi.data_mode; start_from_target / first_behavior / explore_* of the
    intermediate version -> first_policy / explore). The old PI behavior (a greedy-based policy) has no
    equivalent: the new exploration block keeps its defaults."""
    if d.get("schema", 1) >= SCHEMA:
        return d
    d = dict(d)
    shared = {k: d.pop(k) for k in ("eval", "eval_init") if k in d}
    pe = {k: d.pop(k) for k in ("target", "behavior", "compare") if k in d}
    old_pi = dict(d.pop("pi", {}))
    pi = {
        k: old_pi[k]
        for k in ("n_iter", "next_action", "selector", "selector_kwargs", "warm_start")
        if k in old_pi
    }
    if "data" in old_pi:
        pi["data_mode"] = old_pi["data"]
    if "compare" in pe:
        pi["compare"] = pe["compare"]
    if old_pi.get("start_from_target") is False:
        pi["first_policy"] = None
    ex = {}
    if old_pi.get("explore_eps", 0) > 0:
        ex.update(kind="epsilon", eps=old_pi["explore_eps"])
    elif old_pi.get("explore_noise", 0) > 0:
        ex.update(kind="gaussian", sigma=old_pi["explore_noise"])
    for k_old, k_new in (("explore_decay", "decay"), ("explore_floor", "floor")):
        if k_old in old_pi:
            ex[k_new] = old_pi[k_old]
    if ex:
        ex["schedule"] = "decreasing" if ex.get("decay", 1.0) < 1.0 else "constant"
        pi["explore"] = ex
    pe.update(shared)
    pi.update(shared)
    d["pe"], d["pi"] = pe, pi
    return d


# ----------------------------------------------------------------------------- api
def to_dict(cfg: ExperimentConfig) -> dict:
    return {"schema": SCHEMA, **dataclasses.asdict(cfg)}


def from_dict(d: dict) -> ExperimentConfig:
    """Missing optional keys fall back to the dataclass defaults; old (schema 1) dicts are migrated."""
    return _build(ExperimentConfig, migrate(d))


def dumps(cfg: ExperimentConfig) -> str:
    return json.dumps(to_dict(cfg), indent=2)


def loads(text: str) -> ExperimentConfig:
    return from_dict(json.loads(text))


def safe_name(name: str) -> str:
    """File-name-safe version of a user-typed name (letters, digits, _ . - only)."""
    return re.sub(r"[^\w.\-]", "_", name.strip())


def save(cfg: ExperimentConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(cfg))


def load(path: Path) -> ExperimentConfig:
    return loads(path.read_text())


def list_saved(folder: Path) -> List[Path]:
    return sorted(folder.glob("*.json")) if folder.exists() else []
