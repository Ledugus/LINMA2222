import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))

import matplotlib.pyplot as plt
import streamlit as st

import api  # also fills the component registries
import config_form as cf
import config_io as cio
import figures

st.set_page_config(page_title="RL experiments", layout="wide")
PE, PI = "Policy evaluation (vs Monte Carlo)", "Policy iteration"


# ----------------------------------------------------------------------------- config sources
def _sources():
    """{label: ExperimentConfig} for built-in examples and saved json files."""
    src = {f"built-in / {k}": v for k, v in api.builtin_configs().items()}
    for name, path in api.saved_configs().items():
        try:
            src[f"saved / {name}"] = cio.load(path)
        except Exception:
            pass  # skip unreadable files
    return src


def _load():
    cf.apply_config(_sources()[st.session_state.load_choice])


@st.dialog("Save config")
def save_dialog(cfg):
    name = cio.safe_name(st.text_input("File name (without .json)", value=cfg.name))
    path = api.CONFIG_DIR / f"{name}.json"
    if name and path.exists():
        st.warning(f"configs/{path.name} already exists and will be overwritten.")
    if st.button("Save", type="primary", disabled=not name):
        api.save_config(cfg, path)
        st.session_state.save_msg = f"Saved configs/{path.name}"
        st.rerun()


sources = _sources()
if "form_initialized" not in st.session_state:  # first run: start from an example
    cf.apply_config(next(iter(sources.values())))
    st.session_state.form_initialized = True

# ----------------------------------------------------------------------------- layout: widgets
cfg_top = st.container()  # load / save / status, filled below
general = cf.general_form()  # name and seed, shared by both tabs
tab_cfg, tab_run = st.tabs(["Configs", "Run"])

with tab_cfg:
    left, right = st.columns(2)
    with left:
        st.subheader("Learning")
        learning = cf.learning_form()
    with right:
        st.subheader("Data")
        data = cf.data_form()

with tab_run:
    st.subheader("Policies and evaluation")
    run_part = cf.run_form()
    run_area = st.container()  # experiment controls, filled below

# ----------------------------------------------------------------------------- config from all widgets
cfg = cf.assemble(general, learning, data, run_part)
try:
    api.validate(cfg)
    err = None
except Exception as e:
    err = f"{type(e).__name__}: {e}"

with cfg_top:
    c1, c2, c3 = st.columns([3, 1, 1], vertical_alignment="bottom")
    c1.selectbox("Load config", list(sources), key="load_choice")
    c2.button("Load", on_click=_load, use_container_width=True)
    if c3.button("Save…", use_container_width=True, disabled=err is not None):
        save_dialog(cfg)
    if "save_msg" in st.session_state:
        st.success(st.session_state.pop("save_msg"))
    if err:
        st.error(err.splitlines()[0][:300])
    else:
        st.success(f"valid config '{cfg.name}'")


# ----------------------------------------------------------------------------- run panel
def show(fig, filename):
    """Draw a figure with a 'Save as PNG' download button under it."""
    st.pyplot(fig)
    st.download_button(
        "Save as PNG",
        figures.fig_to_png(fig),
        file_name=filename,
        mime="image/png",
        key=f"dl_{filename}",
        on_click="ignore",
    )
    plt.close(fig)


def indicators(s):
    """Row of headline numbers from Result.summary()."""
    c1, c2, c3, c4 = st.columns(4)
    note = f"{s['J'] - s['J_first']:+.3g} vs iteration 0" if "J_first" in s else None
    c1.metric(
        "Mean reward J",
        f"{s['J']:.4g}",
        delta=note,
        delta_color="normal",
        help="Mean over the start states of the discounted reward (higher is better), using the "
        "weights of the start-state sampler (equal if 'weighted' is off).",
    )
    c1.caption(f"±{2 * s['J_se']:.2g} (2 se, Monte Carlo)")
    c2.metric(
        "Clip rate",
        f"{s['clip_rate']:.1%}",
        help="Share of decisions with u on a bound of [-q, Q_MAX - q].",
    )
    if "dJ" in s:
        c3.metric(
            f"ΔJ vs {s['compare']}",
            f"{s['dJ']:+.4g}",
            delta=f"±{2 * s['dJ_se']:.2g} (2 se)",
            delta_color="off",
            help="Paired difference (same dynamics noise). > 0: the policy is better.",
        )
        c4.metric("Start states won", f"{s['win']:.0%}")


with run_area:
    if err:
        st.info("Fix the config (see the status at the top of the page).")
        st.stop()

    kind = st.radio("Experiment", [PE, PI], horizontal=True)
    exp = "evaluation" if kind == PE else "iteration"
    if exp == "evaluation":
        mode = st.radio(
            "Evaluated policy",
            ["target", "behavior"],
            horizontal=True,
            format_func=lambda m: (
                "target policy (data from the behavior policy)"
                if m == "target"
                else "behavior policy itself (bootstrap with its own action)"
            ),
        )
        st.caption(
            f"Config '{cfg.name}': {cfg.eval.n_points} start states, "
            f"{cfg.eval.n_mc} MC rollouts, horizon {cfg.eval.horizon}."
        )
    else:
        mode = None
        st.caption(
            f"Config '{cfg.name}': {cfg.pi.n_iter} iterations, {cfg.eval.n_points} start states, "
            f"{cfg.eval.n_mc} MC rollouts, horizon {cfg.eval.horizon}."
        )
    ids = list(figures.PLOTS[exp])
    if exp == "iteration" and cfg.compare is None:
        ids.remove("delta")
    chosen = st.multiselect(
        "Plots", ids, default=ids, format_func=figures.PLOTS[exp].get
    )

    if st.button("Run", type="primary"):
        if exp == "evaluation":
            with st.spinner("running..."):
                st.session_state.result = api.run(cfg, exp, mode)
        else:
            bar = st.progress(
                0.0,
                text="Policy iteration, then Monte Carlo evaluation of each iterate",
            )
            st.session_state.result = api.run(cfg, exp, progress=bar.progress)
            bar.empty()

    res = st.session_state.get("result")
    if res is not None and res.kind == exp:
        st.subheader(f"Results: {res.config.name}")
        s = res.summary()
        indicators(s)
        it, n_steps, n_traj = None, 200, 5
        if exp == "evaluation":
            st.write(
                f"Q fit: relative RMSE {s['q_rel_rmse']:.3g}  |  RMSE {s['q_rmse']:.3g}  |  "
                f"bias {s['q_bias']:.3g} (>0: reward overestimated)"
            )
        else:
            it = st.slider(
                "Iteration (per start state and trajectories)",
                0,
                s["n_iter"],
                s["n_iter"],
            )
            if "trajectories" in chosen:
                t2, t3 = st.columns(2)
                n_steps = int(t2.number_input("Steps", 10, 2000, 200, step=50))
                n_traj = int(t3.number_input("Trajectories", 1, 50, 5))
        st.dataframe(res.table(it).round(4))
        if exp == "iteration":
            with st.expander("Per-iteration numbers"):
                st.dataframe(res.curve().round(4))
        avail = res.plots()  # what this result actually contains
        if "delta" in chosen and "delta" not in avail:
            st.info(
                "This result was computed without a comparison policy: run again to see the paired Δ."
            )
        for pid in [p for p in ids if p in chosen and p in avail]:
            show(
                res.figure(pid, it, n_steps, n_traj),
                figures.file_name(exp, pid, it, res.config.name),
            )
