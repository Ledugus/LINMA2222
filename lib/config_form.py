"""Config form: one input per config parameter, generated from the registered components.

For every component (features, policy, init sampler, learner, step size) the widgets are
built from the constructor signature: the parameter names and default values (which come
from defaults.py) decide the widget type. New components registered later appear
automatically. Widget state lives in st.session_state under keys "cfg.<path>" (the path of the
field in the ExperimentConfig, e.g. "cfg.pe.eval.n_mc", "cfg.pi.explore.kind").

Form blocks (each draws widgets and returns a dict of ExperimentConfig fields):
    general_form()   name, seed                                  (above the tabs)
    learning_form()  features, learner, stepsize                 (General tab, left)
    data_form()      init, env, data                             (General tab, right)
    pe_form()        pe  = PEConfig: target, behavior, mode, eval start states, MC, compare
    pi_form()        pi  = PIConfig: loop, first policy, exploration, advanced, eval start states, MC, compare
    assemble(*dicts) -> ExperimentConfig
    apply_config(cfg)  fills the whole form from a config (use in a button callback)
"""

from __future__ import annotations

import dataclasses
import inspect
import math

import streamlit as st

import defaults
from config import (
    FEATURES,
    INITS,
    LEARNERS,
    POLICIES,
    STEPSIZES,
    ComponentSpec,
    DataConfig,
    EnvConfig,
    EvalConfig,
    ExperimentConfig,
    ExploreConfig,
    PEConfig,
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
OPTIONAL_SPECS = {
    "compare",
    "first_policy",
}  # None-able components: a checkbox "<key>.on"
FALLBACK = {
    "sigma": getattr(defaults, "DEFAULT_SIGMA_U", 50.0)
}  # params without a default value
GRID_K = getattr(defaults, "DEFAULT_GRID_K", 101)
CHOICES = {  # finite options -> dropdown
    "za": lambda: ["stationary", "zero"],
    "selector": lambda: sorted(SELECTORS),
}
RANGES = {  # (min, max); None = unbounded
    "lam": (0.0, 1.0),
    "eps": (0.0, 1.0),
    "corr": (0.0, 0.999),
    "power": (0.5, 1.0),
    "sigma": (0.0, None),
    "zu_std": (0.0, None),
    "noise_scale": (0.0, None),
    "decay": (0.0, 1.0),
    "floor": (0.0, 1.0),
    "T": (1, None),
    "M": (1, None),
    "n_points": (1, None),
    "n_mc": (2, None),
    "horizon": (1, None),
    "n_iter": (1, None),
    "seed": (0, None),
}

# --- labels of the radio buttons ------------------------------------------------------
MODE_LABELS = {
    "target": "target policy (data from the behavior policy, bootstrap with the target: off-policy)",
    "behavior": "behavior policy itself (bootstrap with its own next action: on-policy)",
}
DATA_MODE_LABELS = {
    "fresh": "fresh: new data at every iteration (the behavior follows the policy)",
    "fixed": "fixed: the data of iteration 1 are reused",
}
NEXT_ACTION_LABELS = {
    "greedy": "greedy: evaluate the current policy (off-policy)",
    "behavior": "behavior: evaluate the exploring policy itself (on-policy)",
}
EXPLORE_LABELS = {
    "greedy": "full greedy (no exploration)",
    "epsilon": "ε-greedy",
    "gaussian": "Gaussian around the greedy action",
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


def _default(cls, name):
    """Default value of a dataclass field."""
    f = next(f for f in dataclasses.fields(cls) if f.name == name)
    return f.default if f.default is not dataclasses.MISSING else f.default_factory()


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
    if isinstance(default, (tuple, list)):  # e.g. q_range, q_cuts: one input per entry
        return tuple(
            _widget(f"{key}.{i}", f"{name}[{i}]", v) for i, v in enumerate(default)
        )
    _ensure(key, str(default), str)
    return st.text_input(name, key=key)


def _radio(key: str, label: str, options, default, labels=None, help=None) -> str:
    """Horizontal radio; the state value is the option itself (labels only change the display)."""
    _ensure(key, default)
    if st.session_state[key] not in options:
        st.session_state[key] = default
    return st.radio(
        label,
        list(options),
        key=key,
        horizontal=True,
        help=help,
        format_func=(lambda o: labels.get(o, o)) if labels else str,
    )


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
    label: str,
    registry,
    prefix: str,
    default_name: str | None = None,
    nested_defaults: dict | None = None,
) -> ComponentSpec:
    """Dropdown for the component type + one input per constructor parameter. Policy-valued
    parameters (`base`, `other`) get a nested bordered sub-form (default type from NESTED, overridable
    with `nested_defaults`). Returns a ComponentSpec."""
    names = sorted(registry._items)
    kname = f"{prefix}.name"
    _ensure(kname, default_name if default_name in names else names[0])
    if st.session_state[kname] not in names:
        st.session_state[kname] = names[0]
    name = st.selectbox(label, names, key=kname)
    cls = registry._items[name]
    sub = f"{prefix}[{name}]"  # parameter keys depend on the chosen type
    nd = {**NESTED, **(nested_defaults or {})}

    scalars, nested = [], []
    sig = inspect.signature(cls).parameters
    for p in sig.values():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) or p.name in HIDDEN:
            continue
        if registry.kind == "policy" and p.name in nd:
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
                pname, POLICIES, f"{sub}.{pname}", nd[pname], nested_defaults
            )
    return ComponentSpec(name, params)


def dataclass_form(cls, prefix: str, skip=()):
    """Inputs for a config dataclass made of scalars (EnvConfig, DataConfig, EvalConfig), from the
    field defaults."""
    items = [
        (f.name, _default(cls, f.name))
        for f in dataclasses.fields(cls)
        if f.name not in HIDDEN and f.name not in skip
    ]
    return cls(**_scalars_form(prefix, items))


def _spec_expanders(
    items, prefix: str = PREFIX, nested_defaults: dict | None = None
) -> dict:
    """items: [(field, title, registry, default_name)]. One collapsed expander per component spec,
    widget keys "<prefix>.<field>...". Returns {field: ComponentSpec}."""
    specs = {}
    for field, title, registry, default_name in items:
        with st.expander(title, expanded=False):
            specs[field] = component_form(
                "type", registry, f"{prefix}.{field}", default_name, nested_defaults
            )
    return specs


def _dataclass_expander(title: str, cls, prefix: str, skip=()):
    with st.expander(title, expanded=False):
        return dataclass_form(cls, prefix, skip)


def _optional_spec(label: str, key: str, default_name: str, default_on: bool = False):
    """Checkbox "<key>.on" + a policy form; returns a ComponentSpec or None when unchecked."""
    _ensure(f"{key}.on", default_on, bool)
    if not st.checkbox(label, key=f"{key}.on"):
        return None
    with st.container(border=True):
        return component_form("type", POLICIES, key, default_name)


# ----------------------------------------------------------------------------- General tab
def general_form() -> dict:
    """Name and seed, shown above the tabs (shared by all panels)."""
    c1, c2 = st.columns([3, 1])
    _ensure(f"{PREFIX}.name", "experiment", str)
    _ensure(f"{PREFIX}.seed", 0, int)
    name = c1.text_input("name", key=f"{PREFIX}.name")
    seed = int(c2.number_input("seed", min_value=0, step=1, key=f"{PREFIX}.seed"))
    return dict(name=name, seed=seed)


def learning_form() -> dict:
    """Learning side: features, learner (lambda is its parameter), step size."""
    return _spec_expanders(
        [
            ("features", "Features", FEATURES, None),
            ("learner", "Learner", LEARNERS, None),
            ("stepsize", "Step size (TD and Q(λ) only)", STEPSIZES, None),
        ]
    )


def data_form() -> dict:
    """Data side: initial states (data collection), environment, data collection numbers."""
    out = _spec_expanders([("init", "Initial states", INITS, None)])
    out["env"] = _dataclass_expander("Environment", EnvConfig, f"{PREFIX}.env")
    out["data"] = _dataclass_expander("Data collection", DataConfig, f"{PREFIX}.data")
    return out


# ----------------------------------------------------------------------------- Policy evaluation tab
def pe_form() -> dict:
    """Policy evaluation: target, behavior, what to evaluate, comparison; evaluation states and MC.
    Returns {"pe": PEConfig}."""
    P, d = f"{PREFIX}.pe", PEConfig()
    c1, c2 = st.columns(2)
    with c1:
        out = _spec_expanders([("target", "Target policy", POLICIES, "lqr")], P)
        out.update(
            _spec_expanders(
                [
                    (
                        "behavior",
                        "Behavior policy (data collection; it has no Q, so use lqr or constant as base)",
                        POLICIES,
                        "epsilon",
                    )
                ],
                P,
                nested_defaults={"base": "lqr"},
            )
        )
        out["mode"] = _radio(
            f"{P}.mode", "Evaluated policy", list(MODE_LABELS), d.mode, MODE_LABELS
        )
        out["compare"] = _optional_spec(
            "Compare with policy (paired Δ)", f"{P}.compare", "constant"
        )
    with c2:
        out.update(
            _spec_expanders(
                [("eval_init", "Evaluation start states", INITS, "stratified")], P
            )
        )
        out["eval"] = _dataclass_expander(
            "Evaluation (Monte Carlo)", EvalConfig, f"{P}.eval"
        )
    return {"pe": PEConfig(**out)}


# ----------------------------------------------------------------------------- Policy iteration tab
def explore_form(prefix: str) -> ExploreConfig:
    """Exploration of the iteration behavior. All inputs stay visible (the irrelevant ones are
    disabled), so their values survive a change of kind."""
    d = ExploreConfig()
    kind = _radio(
        f"{prefix}.kind",
        "Behavior around the current policy",
        list(EXPLORE_LABELS),
        d.kind,
        EXPLORE_LABELS,
    )
    if kind == "greedy":
        st.caption(
            "No exploration: u = π(x), so Q(x, u) is not identifiable in u and the least-squares "
            "fit is degenerate. Use only to see the effect."
        )
    explores = kind != "greedy"
    c1, c2, c3 = st.columns(3)
    with c1:
        _ensure(f"{prefix}.eps", d.eps, float)
        eps = float(
            st.number_input(
                "eps",
                0.0,
                1.0,
                step=0.05,
                format="%g",
                key=f"{prefix}.eps",
                disabled=kind != "epsilon",
                help="Probability of replacing the action by a uniform feasible one.",
            )
        )
    with c2:
        _ensure(f"{prefix}.sigma", d.sigma, float)
        sigma = float(
            st.number_input(
                "sigma",
                0.0,
                step=1.0,
                format="%g",
                key=f"{prefix}.sigma",
                disabled=kind != "gaussian",
                help="Std of the Gaussian noise added to the action (units of u).",
            )
        )
    with c3:
        schedule = _radio(
            f"{prefix}.schedule",
            "Schedule over the iterations",
            ["constant", "decreasing"],
            d.schedule,
            help="Decreasing: strength × max(decay^(i-1), floor) at iteration i.",
        )
    c4, c5, _ = st.columns(3)
    dec = explores and schedule == "decreasing"
    with c4:
        _ensure(f"{prefix}.decay", d.decay, float)
        decay = float(
            st.number_input(
                "decay",
                0.0,
                1.0,
                step=0.05,
                format="%g",
                key=f"{prefix}.decay",
                disabled=not dec,
            )
        )
    with c5:
        _ensure(f"{prefix}.floor", d.floor, float)
        floor = float(
            st.number_input(
                "floor",
                0.0,
                1.0,
                step=0.05,
                format="%g",
                key=f"{prefix}.floor",
                disabled=not dec,
                help="Fraction of the initial strength kept at the end.",
            )
        )
    return ExploreConfig(kind, eps, sigma, schedule, decay, floor)


def pi_form() -> dict:
    """Policy iteration: loop, first policy, exploration, advanced; evaluation states and MC.
    Returns {"pi": PIConfig}."""
    P, d = f"{PREFIX}.pi", PIConfig()
    out = {}
    c1, c2 = st.columns(2)
    with c1:
        with st.expander("Loop", expanded=False):
            out["n_iter"] = _widget(f"{P}.n_iter", "n_iter", d.n_iter)
            out["data_mode"] = _radio(
                f"{P}.data_mode",
                "Data",
                list(DATA_MODE_LABELS),
                d.data_mode,
                DATA_MODE_LABELS,
            )
            out["next_action"] = _radio(
                f"{P}.next_action",
                "Evaluated policy at each iteration",
                list(NEXT_ACTION_LABELS),
                d.next_action,
                NEXT_ACTION_LABELS,
            )
        with st.expander(
            "First policy (evaluated at iteration 1, with the same exploration)",
            expanded=False,
        ):
            out["first_policy"] = _optional_spec(
                "Start from a given policy (the baseline, row 0 of the results)",
                f"{P}.first_policy",
                "lqr",
                default_on=d.first_policy is not None,
            )
        with st.expander("Exploration (around the current policy)", expanded=False):
            out["explore"] = explore_form(f"{P}.explore")
        with st.expander("Advanced", expanded=False):
            out["selector"] = _widget(f"{P}.selector", "selector", d.selector)
            out["selector_kwargs"] = _selector_kwargs(P, out["selector"])
            out["warm_start"] = _widget(f"{P}.warm_start", "warm_start", d.warm_start)
    with c2:
        out.update(
            _spec_expanders(
                [("eval_init", "Evaluation start states", INITS, "stratified")], P
            )
        )
        out["eval"] = _dataclass_expander(
            "Evaluation (Monte Carlo)", EvalConfig, f"{P}.eval"
        )
        out["compare"] = _optional_spec(
            "Compare with policy (paired Δ)", f"{P}.compare", "constant"
        )
    return {"pi": PIConfig(**out)}


# ----------------------------------------------------------------------------- assembling
def assemble(*parts: dict) -> ExperimentConfig:
    """Merge the dicts returned by the form blocks into an ExperimentConfig."""
    merged = {}
    for p in parts:
        merged.update(p)
    return ExperimentConfig(**merged)


# ----------------------------------------------------------------------------- loading a config
def _shallow(obj) -> dict:
    """{field: value} of a dataclass, WITHOUT converting nested dataclasses/specs to dicts."""
    return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}


def _set_values(prefix: str, values: dict) -> None:
    """Write config values into the widget keys "<prefix>.<field>" (recursive)."""
    ss = st.session_state
    for k, v in values.items():
        key = f"{prefix}.{k}"
        if k in OPTIONAL_SPECS:
            ss[f"{key}.on"] = v is not None
            if v is not None:
                _set_spec(key, v)
        elif isinstance(v, ComponentSpec):
            _set_spec(key, v)
        elif dataclasses.is_dataclass(v):
            _set_values(key, _shallow(v))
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
    _set_values(
        PREFIX, _shallow(cfg)
    )  # name, seed, specs, env, data, pe.*, pi.* (recursive)
