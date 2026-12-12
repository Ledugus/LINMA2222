"""Config form: one input per config parameter, generated from the registered components.

For every component (features, policy, init sampler, learner, step size) the widgets are
built from the constructor signature: the parameter names and default values (which come
from defaults.py) decide the widget type. New components registered later appear
automatically. Widget state lives in st.session_state under keys "cfg.<path>".

    cfg = config_form()          # draws the form, returns the current ExperimentConfig
    apply_config(cfg)            # fills the form from a config (use in a button callback)
"""

from __future__ import annotations

import dataclasses
import inspect
import math

import streamlit as st

import defaults
from defaults import EXPAND_DEFAULT
from config import (
    FEATURES,
    INITS,
    LEARNERS,
    POLICIES,
    STEPSIZES,
    ComponentSpec,
    EnvConfig,
    DataConfig,
    EvalConfig,
    ExperimentConfig,
    PIConfig,
)
from policies import SELECTORS

PREFIX = "cfg"

# --- tables that cannot be inferred from the signatures -------------------------------
HIDDEN = {
    "phi",
    "stepsize",
    "rho",
    "selector_kwargs",
}  # injected / global / handled separately
NESTED = {
    "base": "greedy",
    "other": "uniform",
}  # policy-valued params -> sub-form, default type
OPTIONAL_DEFAULTS = {
    "restart_every": 200,
    "record_every": 1000,
}  # None-able ints: value when enabled
FALLBACK = {
    "sigma": getattr(defaults, "DEFAULT_SIGMA_U", 50.0)
}  # params without a default value
GRID_K = getattr(defaults, "DEFAULT_GRID_K", 101)
CHOICES = {  # finite options -> dropdown
    "za": lambda: ["stationary", "zero"],
    "selector": lambda: sorted(SELECTORS),
    "data": lambda: ["fixed", "fresh"],
    "next_action": lambda: ["greedy", "behavior"],
}
RANGES = {  # (min, max); None = unbounded
    "lam": (0.0, 1.0),
    "eps": (0.0, 1.0),
    "corr": (0.0, 0.999),
    "power": (0.5, 1.0),
    "sigma": (0.0, None),
    "zu_std": (0.0, None),
    "T": (1, None),
    "M": (1, None),
    "n_points": (1, None),
    "n_mc": (2, None),
    "horizon": (1, None),
    "n_iter": (1, None),
    "seed": (0, None),
    "noise_scale": (0.0, None),
}


# ----------------------------------------------------------------------------- helpers
def _ensure(key, default, cast=None):
    """Make sure session_state[key] exists (and has type `cast`) before the widget is created.
    Widgets are created WITHOUT a value= argument, so Streamlit never warns about double defaults.
    """
    ss = st.session_state
    if key not in ss:
        ss[key] = cast(default) if cast else default
    elif cast is not None and type(ss[key]) is not cast:
        ss[key] = cast(ss[key])


def _float_step(v: float) -> float:
    return 0.1 if v == 0 else 10.0 ** (math.floor(math.log10(abs(v))) - 1)


def _bound(x, cast):
    return None if x is None else cast(x)


def _widget(key: str, name: str, default):
    """One input for a scalar parameter; the widget type is inferred from `default`."""
    if name in CHOICES:
        opts = CHOICES[name]()
        _ensure(key, default if default in opts else opts[0])
        if st.session_state[key] not in opts:
            st.session_state[key] = opts[0]
        return st.selectbox(name, opts, key=key)
    if isinstance(default, bool):  # before int: bool is an int
        _ensure(key, default, bool)
        return st.checkbox(name, key=key)
    if isinstance(default, int):
        lo, hi = RANGES.get(name, (None, None))
        _ensure(key, default, int)
        return int(
            st.number_input(
                name,
                min_value=_bound(lo, int),
                max_value=_bound(hi, int),
                step=1,
                key=key,
            )
        )
    if isinstance(default, float):
        lo, hi = RANGES.get(name, (None, None))
        _ensure(key, default, float)
        return float(
            st.number_input(
                name,
                min_value=_bound(lo, float),
                max_value=_bound(hi, float),
                step=_float_step(default),
                format="%g",
                key=key,
            )
        )
    if isinstance(default, (tuple, list)):  # e.g. q_range, x0: one input per entry
        return tuple(
            _widget(f"{key}.{i}", f"{name}[{i}]", v) for i, v in enumerate(default)
        )
    _ensure(key, str(default), str)
    return st.text_input(name, key=key)


def _optional(key: str, name: str, on_value: int):
    """Optional int: a checkbox enables the number input; returns None when disabled."""
    _ensure(f"{key}.on", False, bool)
    _ensure(key, on_value, int)
    on = st.checkbox(f"{name} (enabled)", key=f"{key}.on")
    v = st.number_input(name, min_value=1, step=1, key=key, disabled=not on)
    return int(v) if on else None


def _scalars_form(prefix: str, items, ncols: int = 3) -> dict:
    """items: [(name, default)]. Widgets are laid out in up to `ncols` columns. Returns {name: value}."""
    vals = {}
    if not items:
        return vals
    cols = st.columns(min(ncols, len(items)))
    for i, (name, default) in enumerate(items):
        with cols[i % len(cols)]:
            key = f"{prefix}.{name}"
            if default is None:
                if name in OPTIONAL_DEFAULTS:
                    vals[name] = _optional(key, name, OPTIONAL_DEFAULTS[name])
            else:
                vals[name] = _widget(key, name, default)
    return vals


def _selector_kwargs(prefix: str, selector: str) -> dict:
    """Extra input for the grid selector (its K); {} for the other selectors."""
    if selector != "grid":
        return {}
    key = f"{prefix}.K"
    _ensure(key, GRID_K, int)
    return {"K": int(st.number_input("grid K", min_value=2, step=1, key=key))}


# ----------------------------------------------------------------------------- components
def component_form(
    label: str, registry, prefix: str, default_name: str | None = None
) -> ComponentSpec:
    """Dropdown for the component type + one input per constructor parameter. Policy-valued
    parameters (`base`, `other`) get a nested bordered sub-form. Returns a ComponentSpec.
    """
    names = sorted(registry._items)
    kname = f"{prefix}.name"
    _ensure(kname, default_name if default_name in names else names[0])
    if st.session_state[kname] not in names:
        st.session_state[kname] = names[0]
    name = st.selectbox(label, names, key=kname)
    cls = registry._items[name]
    sub = f"{prefix}[{name}]"  # parameter keys depend on the chosen type

    scalars, nested = [], []
    sig = inspect.signature(cls).parameters
    for p in sig.values():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) or p.name in HIDDEN:
            continue
        if registry.kind == "policy" and p.name in NESTED:
            nested.append(p.name)
        else:
            default = FALLBACK.get(p.name, 0.0) if p.default is p.empty else p.default
            scalars.append((p.name, default))

    params = _scalars_form(sub, scalars)
    if "selector_kwargs" in sig and "selector" in params:
        params["selector_kwargs"] = _selector_kwargs(sub, params["selector"])
    for pname in nested:
        with st.container(border=True):
            params[pname] = component_form(
                pname, POLICIES, f"{sub}.{pname}", NESTED[pname]
            )
    return ComponentSpec(name, params)


def dataclass_form(cls, prefix: str):
    """Inputs for a config dataclass (DataConfig, EvalConfig, PIConfig) from its field defaults."""
    items = []
    for f in dataclasses.fields(cls):
        if f.name in HIDDEN:
            continue
        d = f.default if f.default is not dataclasses.MISSING else f.default_factory()
        items.append((f.name, d))
    vals = _scalars_form(prefix, items)
    if cls is PIConfig:
        vals["selector_kwargs"] = _selector_kwargs(prefix, vals["selector"])
    return cls(**vals)


# ----------------------------------------------------------------------------- form blocks
def _spec_expanders(items) -> dict:
    """items: [(field, title, registry, default_name)]. One collapsed expander per component spec."""
    specs = {}
    for field, title, registry, default_name in items:
        with st.expander(title, expanded=EXPAND_DEFAULT):
            specs[field] = component_form(
                "type", registry, f"{PREFIX}.{field}", default_name
            )
    return specs


def _dataclass_expander(title: str, cls, field: str):
    with st.expander(title, expanded=EXPAND_DEFAULT):
        return dataclass_form(cls, f"{PREFIX}.{field}")


def general_form() -> dict:
    """Name and seed, shown above the tabs (shared by the config and run panels)."""
    c1, c2 = st.columns([3, 1])
    _ensure(f"{PREFIX}.name", "experiment", str)
    _ensure(f"{PREFIX}.seed", 0, int)
    name = c1.text_input("name", key=f"{PREFIX}.name")
    seed = int(c2.number_input("seed", min_value=0, step=1, key=f"{PREFIX}.seed"))
    return dict(name=name, seed=seed)


def learning_form() -> dict:
    """Learning side, in this order: features, learner, step size, policy iteration."""
    out = _spec_expanders(
        [
            ("features", "Features", FEATURES, None),
            ("learner", "Learner", LEARNERS, None),
            ("stepsize", "Step size (TD and Q(λ) only)", STEPSIZES, None),
        ]
    )
    return out


def data_form() -> dict:
    """Data side, in this order: initial states, data collection, behavior policy."""
    out = _spec_expanders([("init", "Initial states", INITS, None)])
    out["env"] = _dataclass_expander("Environment", EnvConfig, "env")
    out["data"] = _dataclass_expander("Data collection", DataConfig, "data")
    out.update(_spec_expanders([("behavior", "Behavior policy", POLICIES, None)]))
    return out


def compare_form() -> dict:
    """Optional comparison policy (paired delta). Returns {"compare": ComponentSpec | None}."""
    _ensure(f"{PREFIX}.compare.on", False, bool)
    if not st.checkbox("Compare with policy (paired Δ)", key=f"{PREFIX}.compare.on"):
        return {"compare": None}
    with st.container(border=True):
        return {
            "compare": component_form("type", POLICIES, f"{PREFIX}.compare", "constant")
        }


def run_form() -> dict:
    """Run side: target policy (default lqr), comparison policy, start states and MC settings."""
    c1, c2 = st.columns(2)
    with c1:
        out = _spec_expanders([("target", "Target policy", POLICIES, "lqr")])
        out["pi"] = _dataclass_expander("Policy iteration", PIConfig, "pi")
        out.update(compare_form())
    with c2:
        out.update(
            _spec_expanders(
                [("eval_init", "Evaluation start states", INITS, "stratified")]
            )
        )
        out["eval"] = _dataclass_expander(
            "Evaluation (Monte Carlo)", EvalConfig, "eval"
        )
    return out


def assemble(*parts: dict) -> ExperimentConfig:
    """Merge the dicts returned by the form blocks into an ExperimentConfig."""
    merged = {}
    for p in parts:
        merged.update(p)
    return ExperimentConfig(**merged)


# ----------------------------------------------------------------------------- loading a config
def _set_values(prefix: str, values: dict) -> None:
    ss = st.session_state
    for k, v in values.items():
        key = f"{prefix}.{k}"
        if isinstance(v, ComponentSpec):
            _set_spec(key, v)
        elif k == "selector_kwargs":
            if v and "K" in v:
                ss[f"{prefix}.K"] = int(v["K"])
        elif v is None:
            if k in OPTIONAL_DEFAULTS:
                ss[f"{key}.on"] = False
        elif k in OPTIONAL_DEFAULTS:
            ss[f"{key}.on"], ss[key] = True, int(v)
        elif isinstance(v, (tuple, list)):
            for i, e in enumerate(v):
                ss[f"{key}.{i}"] = e
        else:
            ss[key] = v


def _set_spec(prefix: str, spec: ComponentSpec) -> None:
    st.session_state[f"{prefix}.name"] = spec.name
    _set_values(f"{prefix}[{spec.name}]", spec.params)


def apply_config(cfg: ExperimentConfig) -> None:
    """Fill every input from cfg. Call it from a button callback (or before the form is drawn).
    All old form state is dropped first, so parameters missing in cfg show their defaults.
    """
    for k in [k for k in st.session_state if str(k).startswith(PREFIX + ".")]:
        del st.session_state[k]
    st.session_state[f"{PREFIX}.name"] = cfg.name
    st.session_state[f"{PREFIX}.seed"] = int(cfg.seed)
    for field in (
        "features",
        "behavior",
        "init",
        "eval_init",
        "learner",
        "stepsize",
        "target",
    ):
        _set_spec(f"{PREFIX}.{field}", getattr(cfg, field))
    for field in ("data", "eval", "pi", "env"):
        _set_values(f"{PREFIX}.{field}", dataclasses.asdict(getattr(cfg, field)))
    st.session_state[f"{PREFIX}.compare.on"] = cfg.compare is not None
    if cfg.compare is not None:
        _set_spec(f"{PREFIX}.compare", cfg.compare)
