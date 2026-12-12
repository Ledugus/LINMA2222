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
TITLES = {"evaluation": "Policy evaluation", "iteration": "Policy iteration"}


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
general = cf.general_form()  # name and seed, shared by all tabs
tab_gen, tab_pe, tab_pi = st.tabs(
    ["General", TITLES["evaluation"], TITLES["iteration"]]
)

with tab_gen:
    left, right = st.columns(2)
    with left:
        st.subheader("Learning")
        learning = cf.learning_form()
    with right:
        st.subheader("Data and environment")
        data = cf.data_form()

with tab_pe:
    st.subheader("Policies and evaluation")
    pe = cf.pe_form()
    pe_area = st.container()  # run + results, filled below

with tab_pi:
    st.subheader("Loop, exploration and evaluation")
    pi = cf.pi_form()
    pi_area = st.container()

# ----------------------------------------------------------------------------- config from all widgets
cfg = cf.assemble(general, learning, data, pe, pi)


def _check(exp):
    """First line of the error of the config for one experiment (None: valid; exp None: general part only)."""
    try:
        api.validate(cfg, exp)
        return None
    except Exception as e:
        return f"{type(e).__name__}: {e}".splitlines()[0][:300]


err_gen = _check(None)
errs = {
    "evaluation": err_gen or _check("evaluation"),
    "iteration": err_gen or _check("iteration"),
}

with cfg_top:
    c1, c2, c3 = st.columns([3, 1, 1], vertical_alignment="bottom")
    c1.selectbox("Load config", list(sources), key="load_choice")
    c2.button("Load", on_click=_load, use_container_width=True)
    any_err = any(errs.values())
    if c3.button("Save…", use_container_width=True, disabled=any_err):
        save_dialog(cfg)
    if "save_msg" in st.session_state:
        st.success(st.session_state.pop("save_msg"))
    if err_gen:
        st.error(f"General: {err_gen}")
    else:
        for exp, e in errs.items():
            if e:
                st.error(f"{TITLES[exp]}: {e}")
        if not any_err:
            st.success(f"valid config '{cfg.name}'")


# ----------------------------------------------------------------------------- run areas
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
    note = None
    if "J_first" in s:
        note = f"{s['J'] - s['J_first']:+.3g} vs " + (
            "baseline (row 0)" if s.get("baseline") else "iteration 0"
        )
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


def show_results(res, exp, chosen, ids):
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
            "Row (per start state and trajectories; 0 = baseline if there is one)",
            0,
            s["n_iter"],
            s["n_iter"],
            key="iter_row",
        )
        if "trajectories" in chosen:
            t2, t3 = st.columns(2)
            n_steps = int(
                t2.number_input("Steps", 10, 2000, 200, step=50, key="traj_steps")
            )
            n_traj = int(t3.number_input("Trajectories", 1, 50, 5, key="traj_n"))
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


def run_section(exp):
    """Run button, plot choice and results of one experiment (each tab keeps its own result)."""
    sec = cfg.pe if exp == "evaluation" else cfg.pi
    if errs[exp]:
        st.info(
            f"Fix the config first (see the status at the top of the page): {errs[exp]}"
        )
        return
    ev = sec.eval
    if exp == "evaluation":
        st.caption(
            f"{ev.n_points} start states, {ev.n_mc} MC rollouts, horizon {ev.horizon}; "
            f"evaluating the {sec.mode} policy."
        )
    else:
        st.caption(
            f"{sec.n_iter} iterations, {ev.n_points} start states, {ev.n_mc} MC rollouts, "
            f"horizon {ev.horizon}; exploration: {sec.explore.kind}."
        )
    ids = list(figures.PLOTS[exp])
    if exp == "iteration" and sec.compare is None and "delta" in ids:
        ids.remove("delta")
    chosen = st.multiselect(
        "Plots", ids, default=ids, format_func=figures.PLOTS[exp].get
    )

    if st.button("Run", type="primary", key=f"run_{exp}"):
        try:
            if exp == "evaluation":
                with st.spinner("running..."):
                    st.session_state[f"result_{exp}"] = api.run(cfg, exp, mode=sec.mode)
            else:
                bar = st.progress(
                    0.0,
                    text="Policy iteration, then Monte Carlo evaluation of each row",
                )
                st.session_state[f"result_{exp}"] = api.run(
                    cfg, exp, progress=bar.progress
                )
                bar.empty()
        except Exception as e:
            st.session_state.pop(f"result_{exp}", None)
            st.error(f"{type(e).__name__}: {e}")

    res = st.session_state.get(f"result_{exp}")
    if res is not None:
        show_results(res, exp, chosen, ids)


with pe_area:
    run_section("evaluation")
with pi_area:
    run_section("iteration")
