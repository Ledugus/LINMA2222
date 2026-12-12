"""ExperimentConfig <-> JSON files. Nested ComponentSpecs inside `params` are written as
{"name": ..., "params": {...}} and restored recursively."""

import dataclasses
import json
import re
from pathlib import Path
from typing import List

from config import (
    ComponentSpec,
    DataConfig,
    EnvConfig,
    EvalConfig,
    ExperimentConfig,
    PIConfig,
)

SPEC_FIELDS = (
    "features",
    "behavior",
    "init",
    "eval_init",
    "learner",
    "stepsize",
    "target",
    "compare",
)
SUBCONFIGS = {"data": DataConfig, "eval": EvalConfig, "pi": PIConfig, "env": EnvConfig}


def _spec(d):
    """dict -> ComponentSpec (recursive); None and other values pass through."""
    if isinstance(d, dict) and set(d) == {"name", "params"}:
        return ComponentSpec(d["name"], {k: _spec(v) for k, v in d["params"].items()})
    if isinstance(d, dict):
        return {k: _spec(v) for k, v in d.items()}
    return d


def to_dict(cfg: ExperimentConfig) -> dict:
    return dataclasses.asdict(cfg)


def from_dict(d: dict) -> ExperimentConfig:
    """Missing optional keys fall back to the dataclass defaults."""
    kw = {k: d[k] for k in ("name", "seed") if k in d}
    kw.update({k: _spec(d[k]) for k in SPEC_FIELDS if k in d})
    kw.update({k: cls(**d[k]) for k, cls in SUBCONFIGS.items() if k in d})
    return ExperimentConfig(**kw)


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
