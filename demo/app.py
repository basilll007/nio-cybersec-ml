"""Live class demo: NIO for Cyber Defense on CIC-MalMem-2022.

    streamlit run demo/app.py        (or run_demo.sh / run_demo.bat, which run prepare.py first if needed)

Every live number is shown next to the matching seed-0 value of the original run (results/*) and the 3-seed
RESULTS.md value.  Anything not computed in this session carries a CACHED badge.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
sys.path.insert(0, str(DEMO.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

import live as L
from src.leakage import class_structure, nn_distances, nn_summary
from src.models import make_mlp
from src.nio_input import DEFAULTS, grid_optimum, grid_peaks
from src.nio_inverse import Primer, evaluate_params, one_hot, sgd_unroll

st.set_page_config(page_title="NIO for Cyber Defense: live demo", layout="wide")

# validated reference categorical order (dataviz skill palette.md); text stays in neutral inks
C1_, C2_, C3_, C4_ = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY, INK = "#666666", "#191919"
CLASS_COLORS = {"Benign": C1_, "Ransomware": C2_, "Spyware": C3_, "Trojan": C4_}
DET_LABELS = {"known type (all 52 features)": "known", "novel type (leave-one-type-out)": "novel (LOTO)"}


# ------------------------------------------------------------------------------------------------ helpers
@st.cache_resource(show_spinner="Loading precomputed artifacts ...")
def bundle():
    b = L.load_bundle()
    b["models"] = {k: L.detector_model(v) for k, v in b["detectors"].items()}
    b["Xtr_t"] = torch.tensor(b["X_train"])
    b["ytr_t"] = torch.tensor(b["y_train"])
    b["Xte_t"] = torch.tensor(b["X_test"])
    b["X_S"] = b["X_train"][b["S_idx"]]
    b["mlp"] = make_mlp(len(b["features"]), 2, L.SEED)
    return b


@st.cache_data
def csv(name):
    return pd.read_csv(L.RESULTS / name)


@st.cache_data
def js(name):
    with open(L.RESULTS / name, encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner=False)
def figure_bytes(name: str, width: int = 1100) -> bytes | None:
    """Downscaled PNG of a 300-dpi figure, encoded once per session (re-encoding 16 full-size PNGs on every
    rerun cost about 2.4 s per click)."""
    import io
    from PIL import Image
    p = L.FIGURES / f"{name}.png"
    if not p.exists():
        return None
    im = Image.open(p)
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def badge(text, color):
    if hasattr(st, "badge"):
        st.badge(text, color=color)
    else:
        st.markdown(f":{color}-background[**{text}**]")


def live_badge(note=""):
    badge("LIVE: computed just now on this machine" + (f" ({note})" if note else ""), "green")


def cached_badge(source, rerun_key, on_rerun):
    c1, c2 = st.columns([4, 1])
    with c1:
        badge(f"CACHED: precomputed values from {source}, not computed now", "orange")
    with c2:
        st.button("Re-run live", key=rerun_key, on_click=on_rerun)


def fmt(v, d=4, pct=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    if isinstance(v, str):
        return v
    return f"{100 * v:.{d}f}%" if pct else f"{v:.{d}f}"


def ms(mean, std, d=4):
    return f"{mean:.{d}f} ± {std:.{d}f}"


def compare(rows, live_label="live (this run)"):
    """rows: (quantity, live, original seed 0, RESULTS.md 3-seed)."""
    df = pd.DataFrame(rows, columns=["quantity", live_label, "original run, seed 0", "RESULTS.md (3 seeds)"])
    st.table(df.set_index("quantity"))


def guarded(fn):
    try:
        fn()
    except Exception as e:  # never leave a blank screen on stage
        st.error(f"This tab hit an error: {type(e).__name__}: {e}")
        st.info("Switch on **use precomputed** in this tab to show the original results instead.")
        with st.expander("details"):
            st.code(traceback.format_exc())


def layout(fig, h=360, **kw):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(color=INK), legend=dict(orientation="h", y=1.08, x=0), **kw)
    fig.update_xaxes(gridcolor="#eeeeee", linecolor=GRAY, tickfont=dict(color=GRAY))
    fig.update_yaxes(gridcolor="#eeeeee", linecolor=GRAY, tickfont=dict(color=GRAY))
    return fig


def set_state(**kv):
    def f():
        for k, v in kv.items():
            st.session_state[k] = v
    return f


def artifacts_ok():
    if not L.BUNDLE.exists():
        st.warning("Live artifacts are missing. Run `python demo/prepare.py` (run_demo.sh/.bat does this), "
                   "or switch on **use precomputed**.")
        return False
    return True


# ------------------------------------------------------------------------------------------------ tab 1: A1
def tab_detector():
    st.subheader("A1: Does a memory-forensics detector catch malware it has never seen?")
    pre = st.toggle("use precomputed (results/ only)", key="t1_pre")
    a1 = csv("a1_summary.csv")
    rec = [r for r in js("a1_records.json") if r["seed"] == 0 and r["model"] == "MLP" and r["split"] == "group"]
    s0 = {r["task"]: r for r in rec}
    loto = csv("a1_loto.csv").query("seed == 0 and model == 'MLP'").set_index("unseen_type")
    lsum = csv("a1_loto_summary.csv").query("model == 'MLP'").set_index("unseen_type")
    g = a1.set_index(["split", "task", "model"])

    if pre or not artifacts_ok():
        cached_badge("results/a1_*.json|csv (original run)", "t1_rerun", set_state(t1_pre=False))
        st.image(figure_bytes("fig02_malmem_confusion"), caption="fig02: 4-class confusion, group split")
    else:
        b = bundle()
        meta = b["meta_test"]
        c1, c2 = st.columns([1, 2])
        with c1:
            unseen_mode = st.toggle("Unseen malware type (leave-one-type-out detector)", key="t1_unseen")
            unseen = st.selectbox("unseen type", b["malware_types"], key="t1_type", disabled=not unseen_mode)
            if st.button("Pick a random memory dump", key="t1_pick", type="primary"):
                st.session_state["t1_n"] = st.session_state.get("t1_n", 0) + 1
            n = st.session_state.get("t1_n", 0)
        rng = np.random.default_rng(1000 + n)
        with c2:
            if n == 0:
                st.info("Click **Pick a random memory dump** to score a held-out dump (from a malware binary the "
                        "detector never saw in training).")
            else:
                t0 = time.perf_counter()
                if unseen_mode:
                    pool = np.flatnonzero((meta["MalwareType"] == unseen).to_numpy())
                    i = int(rng.choice(pool))
                    p_loto = L.predict_proba(b["models"][f"loto_{unseen}"], b["X_test_loto"][unseen][i:i + 1])[0]
                    p_known = L.predict_proba(b["models"]["binary"], b["X_test"][i:i + 1])[0]
                    secs = time.perf_counter() - t0
                    live_badge(f"{1000 * secs:.0f} ms")
                    row = meta.iloc[i]
                    st.markdown(f"**Dump:** `{row['Filename'][:60]}...`  \n**True label:** {row['Category']} "
                                f"(type **{row['MalwareType']}**)")
                    st.markdown(f"Detector trained on Benign + {', '.join(t for t in b['malware_types'] if t != unseen)} "
                                f"only: it has **never seen a single {unseen} dump**.")
                    fig = go.Figure(go.Bar(x=[p_loto[1], p_known[1]], y=["leave-one-type-out detector", "known-type detector"],
                                           orientation="h", marker_color=[C2_, C2_], text=[f"{p_loto[1]:.4f}", f"{p_known[1]:.4f}"],
                                           textposition="outside", hovertemplate="P(malware) = %{x:.4f}<extra></extra>"))
                    fig.add_vline(x=0.5, line_dash="dash", line_color=GRAY)
                    fig.update_xaxes(range=[0, 1.15], title="P(malware)")
                    st.plotly_chart(layout(fig, 220), key=f"t1_unseen_chart_{n}")
                    verdict = "MALWARE" if p_loto[1] >= 0.5 else "benign"
                    st.markdown(f"Leave-one-type-out verdict: **{verdict}** (threshold 0.5)")
                else:
                    i = int(rng.integers(len(meta)))
                    pb = L.predict_proba(b["models"]["binary"], b["X_test"][i:i + 1])[0]
                    p4 = L.predict_proba(b["models"]["4class"], b["X_test"][i:i + 1])[0]
                    secs = time.perf_counter() - t0
                    live_badge(f"{1000 * secs:.0f} ms")
                    row = meta.iloc[i]
                    fname = row["Filename"] if row["Class"] == "Benign" else row["Filename"][:60] + "..."
                    st.markdown(f"**Dump:** `{fname}`  \n**True label:** {row['Class']} / {row['MalwareType']}"
                                f" ({row['Category']})  \n**Predicted:** binary **{['Benign', 'Malware'][int(pb.argmax())]}**, "
                                f"4-class **{b['types'][int(p4.argmax())]}**")
                    cc = st.columns(2)
                    fig = go.Figure(go.Bar(x=["Benign", "Malware"], y=pb, marker_color=[C1_, C2_],
                                           text=[f"{v:.3f}" for v in pb], textposition="outside",
                                           hovertemplate="%{x}: %{y:.4f}<extra></extra>"))
                    fig.update_yaxes(range=[0, 1.15], title="probability")
                    cc[0].plotly_chart(layout(fig, 260, title="binary detector"), key=f"t1_bin_{n}")
                    fig = go.Figure(go.Bar(x=b["types"], y=p4, marker_color=[CLASS_COLORS[t] for t in b["types"]],
                                           text=[f"{v:.3f}" for v in p4], textposition="outside",
                                           hovertemplate="%{x}: %{y:.4f}<extra></extra>"))
                    fig.update_yaxes(range=[0, 1.15], title="probability")
                    cc[1].plotly_chart(layout(fig, 260, title="4-class detector (type)"), key=f"t1_4c_{n}")

        st.markdown("**Detectors loaded in this demo** (retrained by prepare.py on this machine, seed 0, group split)")
        lv = b["live"]
        rows = [("binary MLP accuracy", fmt(lv["binary"]["accuracy"]), fmt(s0["binary"]["accuracy"]),
                 ms(g.loc[("group", "binary", "MLP"), "accuracy_mean"], g.loc[("group", "binary", "MLP"), "accuracy_std"])),
                ("4-class MLP accuracy", fmt(lv["4class"]["accuracy"]), fmt(s0["4class"]["accuracy"]),
                 ms(g.loc[("group", "4class", "MLP"), "accuracy_mean"], g.loc[("group", "4class", "MLP"), "accuracy_std"])),
                ("4-class MLP macro-F1", fmt(lv["4class"]["macro_f1"]), fmt(s0["4class"]["macro_f1"]),
                 ms(g.loc[("group", "4class", "MLP"), "macro_f1_mean"], g.loc[("group", "4class", "MLP"), "macro_f1_std"]))]
        for t in b["malware_types"]:
            rows.append((f"unseen {t}: TPR@0.5 (leave-one-type-out)", fmt(lv[f"loto_{t}"]["unseen_TPR@0.5_test"]),
                         fmt(loto.loc[t, "unseen_TPR@0.5_test"]),
                         ms(lsum.loc[t, "unseen_TPR@0.5_test_mean"], lsum.loc[t, "unseen_TPR@0.5_test_std"])))
        compare(rows, "this demo (seed 0)")

    st.markdown("**Split honesty** (results/a1_summary.csv, 3 seeds): keeping every dump of a binary in one split "
                "barely matters for binary detection, but costs the hard 4-class task.")
    tab = []
    for model in ["RF", "MLP", "LR"]:
        for task, col, lab in [("binary", "accuracy", "binary accuracy"), ("4class", "macro_f1", "4-class macro-F1")]:
            r, gg = g.loc[("random", task, model)], g.loc[("group", task, model)]
            tab.append({"model": model, "metric": lab, "random split": ms(r[f"{col}_mean"], r[f"{col}_std"], 3),
                        "group split (honest)": ms(gg[f"{col}_mean"], gg[f"{col}_std"], 3),
                        "change": f"{gg[f'{col}_mean'] - r[f'{col}_mean']:+.3f}"})
    st.table(pd.DataFrame(tab).set_index(["model", "metric"]))


# ------------------------------------------------------------------------------------------------ tab 2: B1
def b1_originals(P):
    r = csv("b1_runs.csv").query("seed == 0 and task == 'binary' and T == 20 and variant == 'fixed' and P == @P").iloc[0]
    s = csv("b1_summary.csv").query("task == 'binary' and T == 20 and variant == 'fixed' and P == @P").iloc[0]
    return r, s


def pooled_b1():
    p = csv("b1_nn_pooled.csv")
    prim = p.query("task == 'binary' and T == '20' and variant == 'fixed' and set == 'nio_primer' and P == 'all'")
    if prim.empty:
        prim = p[(p.task == "binary") & (p["T"].astype(str) == "20") & (p.variant == "fixed") & (p.set == "nio_primer") & (p.P.astype(str) == "all")]
    ctrl = p[(p.variant == "control") & (p.set == "memorised near-copies sd=0.005 (train)")]
    null = p[(p.variant == "control") & (p.set == "nonmember_rows (val)")]
    return prim.iloc[0], ctrl.iloc[0], null.iloc[0]


def tab_b1():
    st.subheader("B1: Released weights → training data? Neural Inverse Optimization (data primer)")
    st.markdown("The auditor knows the architecture, θ₀, the recipe (T = 20 full-batch SGD steps, lr 0.5) and the "
                "**released weights θ_ref**, but not the data. Adam (lr 0.1) learns *P* synthetic rows whose 20-step "
                "training from θ₀ reproduces θ_ref; the gradient flows back through the unrolled SGD loop.")
    c = st.columns([1, 1, 1, 1])
    P = c[0].select_slider("primer rows P", [2, 4, 8, 16], value=16, key="t2_P")
    iters = c[1].slider("NIO iterations", 100, 300, 300, 50, key="t2_iters")
    pre = c[2].toggle("use precomputed", key="t2_pre")
    run = c[3].button("Run NIO primer", key="t2_run", type="primary", disabled=pre)
    if st.session_state.pop("t2_run_now", False):
        run = True
    orig, summ = b1_originals(P)
    prim_pool, ctrl_pool, null_pool = pooled_b1()

    if pre or not artifacts_ok():
        cached_badge("results/b1_runs.csv, b1_curves.json, b1_pca.csv (original run, seed 0, 300 iterations)",
                     "t2_rerun", set_state(t2_pre=False, t2_run_now=True))
        curve = [cv for cv in js("b1_curves.json") if cv["seed"] == 0 and cv["task"] == "binary" and cv["T"] == 20
                 and cv["P"] == P and cv["variant"] == "fixed"][0]["losses"]
        fig = go.Figure(go.Scatter(y=np.array(curve) / 6, mode="lines", line=dict(color=C1_, width=2), name="primer"))
        st.plotly_chart(layout(fig, 280, xaxis_title="NIO iteration", yaxis_title="relative weight error"), key="t2_cached_curve")
        st.table(pd.DataFrame([
            ("twin accuracy (trained on the primer)", fmt(orig.primer_accuracy), ms(summ.primer_accuracy_mean, summ.primer_accuracy_std)),
            (f"{P} random real rows", fmt(orig.subset_accuracy), ms(summ.subset_accuracy_mean, summ.subset_accuracy_std)),
            ("noise primer (NIO start)", fmt(orig.noise_accuracy), ms(summ.noise_accuracy_mean, summ.noise_accuracy_std)),
            ("full data (released model)", fmt(orig.fulldata_accuracy), ms(summ.fulldata_accuracy_mean, summ.fulldata_accuracy_std)),
            ("DCR share closer to train", fmt(orig.nn_frac_closer_to_train, 3), f"pooled {prim_pool.frac_closer_to_train:.3f} (n={int(prim_pool.n_points)})"),
            ("class-difference cosine", fmt(orig.struct_diff_cosine, 3), ms(summ.struct_diff_cosine_mean, summ.struct_diff_cosine_std, 3)),
        ], columns=["quantity", "original run, seed 0", "RESULTS.md (3 seeds)"]).set_index("quantity"))
        pca = csv("b1_pca.csv")
        _pca_plot(pca.query("set == 'real'")[["pc1", "pc2"]].to_numpy(), pca.query("set == 'real'")["label"].to_numpy(),
                  pca.query(f"set == 'nio_primer_P{P}'")[["pc1", "pc2"]].to_numpy(), pca.query(f"set == 'nio_primer_P{P}'")["label"].to_numpy(),
                  None, "t2_cached_pca")
        return

    b = bundle()
    if run:
        model, th0, ref = b["mlp"], b["theta0"], b["theta_ref"]
        prog = st.progress(0.0, text="NIO running ...")
        ph = st.empty()

        def cb(it, losses):
            prog.progress(it / iters, text=f"NIO iteration {it}/{iters}: relative weight error {losses[-1] / 6:.3f}")
            fig = go.Figure(go.Scatter(y=np.array(losses) / 6, mode="lines", line=dict(color=C1_, width=2)))
            fig.update_xaxes(range=[0, iters])
            ph.plotly_chart(layout(fig, 280, xaxis_title="NIO iteration", yaxis_title="relative weight error (1 = no closer than θ₀)"),
                            key=f"t2_live_curve_{it}")

        t0 = time.perf_counter()
        res = L.run_nio_live(model, th0, ref, len(b["features"]), 2, P, L.B1["T"], L.B1["lr_inner"], iters, L.B1["nio_lr"], callback=cb)
        Xte_t, yte = b["Xte_t"], b["y_test_binary"]
        twin = evaluate_params(model, res["params"], Xte_t, yte, 2)["accuracy"]
        idx = b["subset_idx"][P]
        sub = sgd_unroll(model, th0, b["Xtr_t"][idx], one_hot(b["ytr_t"][idx], 2), L.B1["T"], L.B1["lr_inner"])
        sub_acc = evaluate_params(model, sub, Xte_t, yte, 2)["accuracy"]
        noise = Primer(P, len(b["features"]), 2, L.SEED)
        npar = sgd_unroll(model, th0, noise.x.detach(), noise.labels(), L.B1["T"], L.B1["lr_inner"])
        noise_acc = evaluate_params(model, npar, Xte_t, yte, 2)["accuracy"]
        px, py = res["x"].numpy(), res["y"].numpy()
        nn = nn_summary(*nn_distances(px, b["X_S"], b["X_test"]))
        st_ = class_structure(px, py, b["X_train"], b["y_train"], b["features"])
        st_noise = class_structure(noise.x.detach().numpy(), noise.labels().numpy(), b["X_train"], b["y_train"], b["features"])
        st.session_state["t2_res"] = {"P": P, "iters": iters, "losses": res["losses"], "twin": twin, "sub": sub_acc,
                                      "noise": noise_acc, "full": b["live"]["b1_reference"]["accuracy"],
                                      "relerr": res["final_loss"] / 6, "nn": nn, "struct": st_, "struct_noise": st_noise,
                                      "px": px, "py": py.argmax(1), "seconds": time.perf_counter() - t0}
        prog.empty(); ph.empty()

    r = st.session_state.get("t2_res")
    if r is None:
        st.info("Pick P and iterations, then **Run NIO primer** (about 3–10 s on a laptop CPU).")
        return
    if (r["P"], r["iters"]) != (P, iters):
        st.warning(f"Showing the last live run (P = {r['P']}, {r['iters']} iterations). Press Run for the new settings.")
    live_badge(f"P = {r['P']}, {r['iters']} iterations, {r['seconds']:.1f} s")
    orig, summ = b1_originals(r["P"])
    note = "" if r["iters"] == 300 else f" (original: 300 it, this: {r['iters']})"
    fig = go.Figure(go.Scatter(y=np.array(r["losses"]) / 6, mode="lines", line=dict(color=C1_, width=2), name="live"))
    st.plotly_chart(layout(fig, 260, xaxis_title="NIO iteration", yaxis_title="relative weight error"), key="t2_final_curve")

    st.markdown("**1 · Is the primer useful training data?** (test accuracy of a twin trained 20 SGD steps from θ₀)")
    compare([
        (f"twin trained on the {r['P']}-row primer{note}", fmt(r["twin"]), fmt(orig.primer_accuracy), ms(summ.primer_accuracy_mean, summ.primer_accuracy_std)),
        (f"{r['P']} random real rows (same rows as original run)", fmt(r["sub"]), fmt(orig.subset_accuracy), ms(summ.subset_accuracy_mean, summ.subset_accuracy_std)),
        (f"{r['P']}-row Gaussian noise primer (NIO start)", fmt(r["noise"]), fmt(orig.noise_accuracy), ms(summ.noise_accuracy_mean, summ.noise_accuracy_std)),
        ("all 40,868 training rows (released model)", fmt(r["full"]), fmt(orig.fulldata_accuracy), ms(summ.fulldata_accuracy_mean, summ.fulldata_accuracy_std)),
        (f"relative weight error{note}", fmt(r["relerr"], 3), fmt(orig.nio_rel_weight_error, 3), ms(summ.nio_rel_weight_error_mean, summ.nio_rel_weight_error_std, 3)),
    ])

    st.markdown("**2 · Records or structure?** Distance-to-closest-record test: is each primer row closer to a training "
                "row than to a held-out row?  A memorised record would be (positive control).")
    nn, ctrl, null = r["nn"], b["controls"]["near-copies sd=0.005 (train)"], b["controls"]["nonmember_rows (val)"]
    dcr = pd.DataFrame([
        {"set": f"NIO primer (live, P = {r['P']})", "n": nn["n_points"], "median dist. to nearest train row": nn["d_train_median"],
         "share closer to train": nn["frac_closer_to_train"], "binomial p": nn["binom_p_greater"]},
        {"set": "positive control: near-copies of train rows (prepare.py)", "n": ctrl["n_points"],
         "median dist. to nearest train row": ctrl["d_train_median"], "share closer to train": ctrl["frac_closer_to_train"], "binomial p": ctrl["binom_p_greater"]},
        {"set": "null control: real non-member rows (prepare.py)", "n": null["n_points"], "median dist. to nearest train row": null["d_train_median"],
         "share closer to train": null["frac_closer_to_train"], "binomial p": null["binom_p_greater"]},
        {"set": f"original seed-0 primer, P = {r['P']}", "n": r["P"], "median dist. to nearest train row": orig.nn_d_train_median,
         "share closer to train": orig.nn_frac_closer_to_train, "binomial p": orig.nn_binom_p_greater},
        {"set": "RESULTS.md: all primers pooled (3 seeds)", "n": int(prim_pool.n_points), "median dist. to nearest train row": prim_pool.d_train_median,
         "share closer to train": prim_pool.frac_closer_to_train, "binomial p": prim_pool.binom_p_greater},
        {"set": "RESULTS.md: near-copy control pooled", "n": int(ctrl_pool.n_points), "median dist. to nearest train row": ctrl_pool.d_train_median,
         "share closer to train": ctrl_pool.frac_closer_to_train, "binomial p": ctrl_pool.binom_p_greater},
    ])
    st.dataframe(dcr.style.format({"median dist. to nearest train row": "{:.3f}", "share closer to train": "{:.3f}", "binomial p": "{:.2g}"}),
                 hide_index=True)
    st.markdown(f"Primer rows sit **{nn['d_train_median']:.2f}** from the nearest real record; real records sit "
                f"**{null['d_holdout_median']:.3f}** from each other (seed 0; RESULTS.md pooled {null_pool.d_holdout_median:.3f}). "
                f"With only P = {r['P']} points the live p-value has little power: the pooled test in RESULTS.md is the evidence.")
    s, sn = r["struct"], r["struct_noise"]
    compare([("malware − benign direction: cosine to real", fmt(s["diff_cosine_mean"], 3), fmt(orig.struct_diff_cosine, 3),
              ms(summ.struct_diff_cosine_mean, summ.struct_diff_cosine_std, 3)),
             ("… same for the noise primer (null)", fmt(sn["diff_cosine_mean"], 3), fmt(orig.noise_struct_diff_cosine, 3),
              ms(summ.noise_struct_diff_cosine_mean, summ.noise_struct_diff_cosine_std, 3)),
             ("top-15 separating features recovered", f"{s['top_overlap_mean']:.0f}/15", f"{orig.struct_top15_overlap:.0f}/15",
              ms(summ.struct_top15_overlap_mean, summ.struct_top15_overlap_std, 1))])
    pca = b["pca"]
    proj = (r["px"] - pca["mean"]) @ pca["components"].T
    _pca_plot(pca["real_xy"], pca["real_label"], proj, r["py"], pca["explained"], "t2_live_pca")


def _pca_plot(real_xy, real_lab, prim_xy, prim_lab, expl, key):
    fig = go.Figure()
    for lab, name, col in [(0, "real benign", C1_), (1, "real malware", C2_)]:
        m = real_lab == lab
        fig.add_trace(go.Scattergl(x=real_xy[m, 0], y=real_xy[m, 1], mode="markers", name=name,
                                   marker=dict(color=col, size=4, opacity=0.35), hoverinfo="skip"))
    for lab, name, col in [(0, "primer row, label benign", C1_), (1, "primer row, label malware", C2_)]:
        m = prim_lab == lab
        fig.add_trace(go.Scatter(x=prim_xy[m, 0], y=prim_xy[m, 1], mode="markers", name=name,
                                 marker=dict(color=col, size=14, symbol="x", line=dict(color=INK, width=1.5)),
                                 hovertemplate="PC1 %{x:.2f}, PC2 %{y:.2f}<extra>" + name + "</extra>"))
    t = "PCA of real training rows (fit on train) with primer rows overlaid"
    if expl:
        t += f": PC1 {100 * expl[0]:.0f}%, PC2 {100 * expl[1]:.0f}% of variance"
    st.markdown(f"**3 · {t}**")
    st.plotly_chart(layout(fig, 420, xaxis_title="PC1", yaxis_title="PC2"), key=key)


# ------------------------------------------------------------------------------------------------ tab 3: B3
def tab_b3():
    st.subheader("B3: Does DP-style noise stop the primer?")
    st.markdown("The defender trains the released model with DP-SGD-style updates (per-example clipping C = 1, lot 256, "
                "Gaussian noise σ·C, T = 20, lr 0.5; **no privacy accounting, no ε claimed**). The attacker then runs the "
                "plain P = 16 primer (300 iterations) against it.")
    c = st.columns([2, 1, 1])
    sigma = c[0].select_slider("DP noise multiplier σ", [0.0, 0.5, 1.0, 2.0, 4.0, 8.0], value=2.0, key="t3_sigma")
    pre = c[1].toggle("use precomputed", key="t3_pre")
    run = c[2].button("Train DP model + attack", key="t3_run", type="primary", disabled=pre)
    if st.session_state.pop("t3_run_now", False):
        run = True
    summ = csv("b3_summary.csv").query("attacker == 'plain' and P == 16")
    runs = csv("b3_runs.csv").query("seed == 0 and attacker == 'plain' and P == 16").set_index("defence")
    name = f"dp_sigma={sigma:g}"

    if pre or not artifacts_ok():
        cached_badge("results/b3_runs.csv (original run, seed 0)", "t3_rerun", set_state(t3_pre=False, t3_run_now=True))
        o = runs.loc[name]
        _b3_plot(summ, runs, None, sigma)
        st.table(pd.DataFrame([("released (DP) model accuracy", fmt(o.ref_accuracy)), ("primer twin accuracy", fmt(o.twin_accuracy)),
                               ("loss-based membership-inference AUC", fmt(o.mia_auc, 3))],
                              columns=["quantity", "original run, seed 0"]).set_index("quantity"))
        return

    b = bundle()
    if run:
        model, th0 = b["mlp"], b["theta0"]
        prog = st.progress(0.0, text=f"training the DP-style released model (σ = {sigma:g}) ...")
        t0 = time.perf_counter()
        ref = L.dp_reference(model, th0, b["Xtr_t"], b["ytr_t"], sigma)
        t_ref = time.perf_counter() - t0
        ref_acc = evaluate_params(model, ref, b["Xte_t"], b["y_test_binary"], 2)["accuracy"]
        mi = L.mia_member_rows(len(b["X_train"]), len(b["X_test"]))
        mia = L.loss_mia_auc(model, ref, b["Xtr_t"][mi], b["ytr_t"][mi], b["Xte_t"], torch.tensor(b["y_test_binary"]))
        ph = st.empty()

        def cb(it, losses):
            prog.progress(it / L.B3["iters"], text=f"attacker's primer: iteration {it}/{L.B3['iters']}")
            fig = go.Figure(go.Scatter(y=np.array(losses) / 6, mode="lines", line=dict(color=C1_, width=2)))
            fig.update_xaxes(range=[0, L.B3["iters"]])
            ph.plotly_chart(layout(fig, 220, xaxis_title="NIO iteration", yaxis_title="relative weight error"), key=f"t3_curve_{it}")

        res = L.run_nio_live(model, th0, ref, len(b["features"]), 2, L.B3["P"], L.B1["T"], L.B1["lr_inner"], L.B3["iters"],
                             L.B1["nio_lr"], callback=cb)
        twin = evaluate_params(model, res["params"], b["Xte_t"], b["y_test_binary"], 2)["accuracy"]
        st.session_state["t3_res"] = {"sigma": sigma, "ref_acc": ref_acc, "twin": twin, "mia": mia,
                                      "relerr": res["final_loss"] / 6, "t_ref": t_ref, "seconds": time.perf_counter() - t0}
        prog.empty(); ph.empty()

    r = st.session_state.get("t3_res")
    if r is None:
        _b3_plot(summ, runs, None, sigma)
        st.info("Pick σ and press **Train DP model + attack** (about 10 s).")
        return
    if r["sigma"] != sigma:
        st.warning(f"Showing the last live run (σ = {r['sigma']:g}). Press the button for σ = {sigma:g}.")
    live_badge(f"σ = {r['sigma']:g}: DP training {r['t_ref']:.1f} s, total {r['seconds']:.1f} s")
    _b3_plot(summ, runs, r, r["sigma"])
    o = runs.loc[f"dp_sigma={r['sigma']:g}"]
    sm = summ.set_index("defence").loc[f"dp_sigma={r['sigma']:g}"]
    un = summ.set_index("defence").loc["none"]
    compare([("released (DP-trained) model accuracy", fmt(r["ref_acc"]), fmt(o.ref_accuracy), ms(sm.ref_accuracy_mean, sm.ref_accuracy_std)),
             ("primer twin accuracy (P = 16)", fmt(r["twin"]), fmt(o.twin_accuracy), ms(sm.twin_accuracy_mean, sm.twin_accuracy_std)),
             ("relative weight error", fmt(r["relerr"], 3), fmt(o.nio_rel_weight_error, 3), ms(sm.nio_rel_weight_error_mean, sm.nio_rel_weight_error_std, 3)),
             ("loss-based membership-inference AUC", fmt(r["mia"], 3), fmt(o.mia_auc, 3), ms(sm.mia_auc_mean, sm.mia_auc_std, 3)),
             ("undefended: released / twin accuracy", "n/a", f"{runs.loc['none'].ref_accuracy:.4f} / {runs.loc['none'].twin_accuracy:.4f}",
              f"{un.ref_accuracy_mean:.4f} / {un.twin_accuracy_mean:.4f}")])
    st.markdown("Takeaway: DP-style noise costs about 1 point of released accuracy, yet the primer still extracts a "
                "working twin. It protects *records* (MIA stays at chance), not the detector's *function*.")


def _b3_plot(summ, runs, r, sigma):
    dp = summ[summ.defence.str.startswith("dp_sigma")]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dp.ref_accuracy_mean, y=dp.twin_accuracy_mean, mode="lines+markers+text", name="DP-style, 3-seed mean ± std",
                             line=dict(color=C1_, width=2), marker=dict(size=9, color=C1_),
                             error_y=dict(array=dp.twin_accuracy_std, color=C1_, thickness=1),
                             text=[f"σ={s:g}" for s in dp.dp_sigma], textposition="top center", textfont=dict(color=GRAY),
                             hovertemplate="released %{x:.4f}<br>twin %{y:.4f}<extra>%{text}</extra>"))
    un = summ[summ.defence == "none"].iloc[0]
    fig.add_trace(go.Scatter(x=[un.ref_accuracy_mean], y=[un.twin_accuracy_mean], mode="markers+text", name="undefended (3-seed mean)",
                             marker=dict(size=11, color=C3_, symbol="diamond"), text=["undefended"], textposition="bottom center",
                             textfont=dict(color=GRAY), hovertemplate="released %{x:.4f}<br>twin %{y:.4f}<extra>undefended</extra>"))
    o = runs.loc[f"dp_sigma={sigma:g}"]
    fig.add_trace(go.Scatter(x=[o.ref_accuracy], y=[o.twin_accuracy], mode="markers", name=f"original seed 0, σ = {sigma:g}",
                             marker=dict(size=14, color="white", line=dict(color=INK, width=2), symbol="circle"),
                             hovertemplate="released %{x:.4f}<br>twin %{y:.4f}<extra>original seed 0</extra>"))
    if r is not None:
        fig.add_trace(go.Scatter(x=[r["ref_acc"]], y=[r["twin"]], mode="markers", name=f"LIVE, σ = {r['sigma']:g}",
                                 marker=dict(size=18, color=C2_, symbol="star", line=dict(color=INK, width=1)),
                                 hovertemplate="released %{x:.4f}<br>twin %{y:.4f}<extra>live</extra>"))
    st.plotly_chart(layout(fig, 400, xaxis_title="released model accuracy (utility)",
                           yaxis_title="primer twin accuracy (what leaks)"), key="t3_plot" + ("_live" if r else ""))


# ------------------------------------------------------------------------------------------------ tab 4: C1
def c1_original(t, det, lam, mu, q):
    """Matching seed-0 row of the original run (and the 3-seed summary when it exists)."""
    if q == 1.0 and np.isclose(lam, 0.05) and np.isclose(mu, 0.5):
        o = csv("c1_main.csv").query("seed == 0 and type == @t and detector == @det").iloc[0]
        s = csv("c1_main_summary.csv").query("type == @t and detector == @det").iloc[0]
        return o, s, "results/c1_main.csv"
    if q == 1.0:
        p = csv("c1_pareto.csv")
        o = p[(p.seed == 0) & (p.type == t) & (p.detector == det) & np.isclose(p["lambda"], lam) & np.isclose(p.mu, mu)]
        return (o.iloc[0] if len(o) else None), None, "results/c1_pareto.csv"
    if det == "known" and np.isclose(lam, 0.05) and np.isclose(mu, 0.5):
        d = csv("c1_detector_quality.csv")
        o = d[(d.seed == 0) & (d.type == t) & np.isclose(d.q, q)]
        return (o.iloc[0] if len(o) else None), None, "results/c1_detector_quality.csv"
    return None, None, ""


def _sir_fig(ev_cur, ev_def, title_note=""):
    tt = np.arange(len(ev_cur["I"])) * 0.1
    fig = go.Figure()
    for k, col, nm in [("S", C1_, "susceptible"), ("I", C2_, "infected"), ("R", C3_, "recovered")]:
        fig.add_trace(go.Scatter(x=tt, y=ev_cur[k], mode="lines", line=dict(color=col, width=2), name=f"{nm}{title_note}",
                                 hovertemplate="t=%{x:.1f}: %{y:.4f}<extra>" + nm + "</extra>"))
    if ev_def is not None:
        fig.add_trace(go.Scatter(x=tt, y=ev_def["I"], mode="lines", line=dict(color=C2_, width=2, dash="dash"),
                                 name="infected, default policy [0.3, 0.4, 0.5]",
                                 hovertemplate="t=%{x:.1f}: %{y:.4f}<extra>default</extra>"))
    fig.update_yaxes(range=[0, 1])
    return layout(fig, 340, xaxis_title="time", yaxis_title="fraction of hosts")


def _policy_fig(hx, iters):
    hx = np.asarray(hx)
    fig = go.Figure()
    for j, (col, nm, dash) in enumerate([(C1_, "x1 firewall", "solid"), (C2_, "x2 response", "dash"), (C3_, "τ alert threshold", "dot")]):
        fig.add_trace(go.Scatter(y=hx[:, j], mode="lines", line=dict(color=col, width=2, dash=dash), name=nm))
    fig.update_xaxes(range=[0, iters]); fig.update_yaxes(range=[0, 1])
    return layout(fig, 300, xaxis_title="Adam iteration", yaxis_title="policy value")


def tab_c1():
    st.subheader("C1: Containment policy by Neural Input Optimization (detector in the loop)")
    st.markdown("SIR malware spread (Ch7): β = 0.5(1 − 0.8·x₁), γ = 0.05 + 0.45·x₂·q·TPR(τ), loss = peak infection + "
                "λ(x₁² + x₂²) + μ·x₂·FPR(τ). TPR/FPR come from the **real detector's scores** on held-out dumps. "
                "β₀, λ, μ and q are illustrative assumptions.")
    weak = bundle()["weak_plugin"] if L.BUNDLE.exists() else json.load(open(L.RESULTS / "c1_meta.json"))["weak_detector"].split(":")[1]
    dets = {**DET_LABELS, f"weak: {weak} plugin only (lowest validation AUC > 0.6)": f"plugin:{weak}"}
    c = st.columns(5)
    t = c[0].selectbox("malware type", ["Ransomware", "Spyware", "Trojan"], key="t4_type")
    det = dets[c[1].selectbox("detector", list(dets), key="t4_det")]
    lam = c[2].select_slider("λ (deployment cost)", L.C1_LAMS, value=0.05, key="t4_lam")
    mu = c[3].select_slider("μ (false-quarantine cost)", L.C1_MUS, value=0.5, key="t4_mu")
    q = c[4].select_slider("q (detection quality)", L.C1_QS, value=1.0, key="t4_q")
    pre = st.toggle("use precomputed", key="t4_pre")
    orig, summ, src = c1_original(t, det, lam, mu, q)

    if pre or not artifacts_ok():
        cached_badge(f"{src or 'results/'} (original run, seed 0)", "t4_rerun", set_state(t4_pre=False, t4_run_now=True))
        default_setting = q == 1.0 and np.isclose(lam, 0.05) and np.isclose(mu, 0.5)
        if default_setting:
            cv = [x for x in js("c1_convergence.json") if x["type"] == t and x["detector"] == det][0]
            tr = [x for x in js("c1_trajectories.json") if x["type"] == t and x["detector"] == det][0]
            cc = st.columns(2)
            cc[0].plotly_chart(_policy_fig(np.c_[cv["x1"], cv["x2"], cv["tau"]], 300), key="t4_cached_pol")
            cc[1].plotly_chart(_sir_fig({k: np.array(v) for k, v in tr["nio"].items()}, {k: np.array(v) for k, v in tr["default"].items()}),
                               key="t4_cached_sir")
        if orig is not None:
            st.table(pd.DataFrame([("policy (x1, x2, τ)", f"({orig.x1_firewall:.3f}, {orig.x2_response:.3f}, {orig.x3_tau:.3f})"),
                                   ("peak infection", f"{orig.peak_pct:.3f}%")], columns=["quantity", "original run, seed 0"]).set_index("quantity"))
        else:
            st.info("The original run has no stored result for this combination: press **Re-run live**.")
        return

    b = bundle()
    bank = L.make_bank(b["bank"][(t, det)])
    ev_def = L.evaluate_policy(DEFAULTS["default_policy"], bank, lam, mu, q)

    st.markdown("**Manual policy** (instant)")
    m = st.columns(3)
    x1 = m[0].slider("x1 firewall", 0.0, 1.0, 0.3, 0.01, key="t4_x1")
    x2 = m[1].slider("x2 automated response", 0.0, 1.0, 0.4, 0.01, key="t4_x2")
    tau = m[2].slider("τ alert threshold", 0.0, 1.0, 0.5, 0.01, key="t4_tau")
    ev = L.evaluate_policy([x1, x2, tau], bank, lam, mu, q)
    k = st.columns(5)
    k[0].metric("peak infection", f"{100 * ev['peak']:.2f}%", f"{100 * (ev['peak'] - ev_def['peak']):+.2f} pts vs default",
                delta_color="inverse")
    k[1].metric("objective", f"{ev['loss']:.4f}")
    k[2].metric("TPR(τ)", f"{ev['tpr']:.3f}")
    k[3].metric("FPR(τ)", f"{ev['fpr']:.4f}")
    k[4].metric("detector AUC (this bank)", f"{b['bank'][(t, det)]['detector_AUC']:.4f}")
    st.plotly_chart(_sir_fig(ev, ev_def), key="t4_manual_sir")

    st.markdown("**Optimize with NIO:** Adam (lr 0.05, 300 iterations, start x = 0.5) through the differentiable SIR")
    run_now = st.session_state.pop("t4_run_now", False)
    if st.button("Optimize with NIO", key="t4_run", type="primary") or run_now:
        prog = st.progress(0.0, text="Adam through the SIR ...")
        cc = st.columns(2)
        ph_pol, ph_sir = cc[0].empty(), cc[1].empty()
        mt = st.empty()

        def cb(it, hx, hl):
            prog.progress(it / DEFAULTS["iters"], text=f"Adam iteration {it}/{DEFAULTS['iters']}")
            ph_pol.plotly_chart(_policy_fig(hx, DEFAULTS["iters"]), key=f"t4_pol_{it}")
            e = L.evaluate_policy(hx[-1], bank, lam, mu, q)
            ph_sir.plotly_chart(_sir_fig(e, ev_def, " (current NIO policy)"), key=f"t4_sir_{it}")
            mt.markdown(f"x1 = **{hx[-1][0]:.3f}**, x2 = **{hx[-1][1]:.3f}**, τ = **{hx[-1][2]:.3f}**, "
                        f"peak = **{100 * e['peak']:.2f}%**, objective = {hl[-1]:.4f}")

        t0 = time.perf_counter()
        res = L.optimize_live(bank, lam, mu, q, callback=cb, every=20)
        g, peaks, _, fpr_g = grid_peaks(bank, DEFAULTS, q=q)
        go_ = grid_optimum(g, peaks[0], fpr_g[0], lam, mu)
        st.session_state["t4_res"] = {"key": (t, det, lam, mu, q), "x": res["x"], "hist_x": res["hist_x"],
                                      "ev": L.evaluate_policy(res["x"], bank, lam, mu, q), "ev_def": ev_def, "grid": go_,
                                      "seconds": time.perf_counter() - t0}
        prog.empty(); mt.empty(); ph_pol.empty(); ph_sir.empty()

    r = st.session_state.get("t4_res")
    if r is None:
        st.info("Press **Optimize with NIO** (about 20 s on this laptop). The policy and the curves animate while it runs.")
    else:
        if r["key"] != (t, det, lam, mu, q):
            st.warning("Showing the last live optimisation (type %s, detector %s, λ %g, μ %g, q %g). Press the button for "
                       "the current selection." % r["key"])
        live_badge(f"{r['seconds']:.1f} s")
        cc = st.columns(2)
        cc[0].plotly_chart(_policy_fig(r["hist_x"], DEFAULTS["iters"]), key="t4_final_pol")
        cc[1].plotly_chart(_sir_fig(r["ev"], r["ev_def"], " (NIO policy)"), key="t4_final_sir")
        rt, rdet, rlam, rmu, rq = r["key"]
        o, s, src = c1_original(rt, rdet, rlam, rmu, rq)
        x, e, gd = r["x"], r["ev"], r["grid"]
        rows = [("NIO policy (x1, x2, τ)", f"({x[0]:.3f}, {x[1]:.3f}, {x[2]:.3f})",
                 f"({o.x1_firewall:.3f}, {o.x2_response:.3f}, {o.x3_tau:.3f})" if o is not None else "n/a",
                 f"({s.x1_firewall_mean:.3f}, {s.x2_response_mean:.3f}, {s.x3_tau_mean:.3f})" if s is not None else "n/a"),
                ("peak infection, NIO policy", f"{100 * e['peak']:.3f}%", f"{o.peak_pct:.3f}%" if o is not None else "n/a",
                 ms(s.peak_pct_mean, s.peak_pct_std, 3) + "%" if s is not None else "n/a"),
                ("peak infection, default [0.3, 0.4, 0.5]", f"{100 * r['ev_def']['peak']:.3f}%",
                 f"{o.default_peak_pct:.3f}%" if o is not None and "default_peak_pct" in o else "n/a",
                 ms(s.default_peak_pct_mean, s.default_peak_pct_std, 3) + "%" if s is not None else "n/a"),
                ("objective: NIO / 21³ grid optimum (live check)", f"{e['loss']:.4f} / {gd['loss']:.4f}",
                 (f"{o.loss:.4f} / {o.grid_loss:.4f}" if "grid_loss" in o else f"{o.loss:.4f}") if o is not None else "n/a",
                 f"{s.loss_mean:.4f} / {s.grid_loss_mean:.4f}" if s is not None else "n/a")]
        compare(rows)
        gap = 100 * (e["loss"] - gd["loss"]) / gd["loss"]
        st.markdown(f"Brute-force check: NIO is **{gap:+.2f}%** vs the best of 9,261 grid policies "
                    f"(grid best: x1 {gd['x'][0]:.2f}, x2 {gd['x'][1]:.2f}, τ {gd['x'][2]:.2f}). Comparison source: {src or 'none'}.")

    dq = csv("c1_detector_quality.csv").query("seed == 0 and type == @t").sort_values("q", ascending=False)
    with st.expander("Original run: as detection weakens (q ↓), the optimizer buys firewall (known detector, seed 0)"):
        st.table(dq[["q", "x1_firewall", "x2_response", "x3_tau", "peak_pct"]].round(3).set_index("q"))


# ------------------------------------------------------------------------------------------------ tab 5
GALLERY = [("fig04_split_honesty", "random vs group vs leave-one-type-out"), ("fig02_malmem_confusion", "4-class confusion (group split)"),
           ("fig19_plugin_detectors", "one detector per Volatility plugin"), ("fig03_malmem_importance", "permutation importance"),
           ("fig07_primer_vs_baselines", "primer vs baselines (key figure)"), ("fig06_primer_convergence", "NIO convergence"),
           ("fig09_leakage_nn", "nearest-neighbour leakage test"), ("fig10_primer_pca", "PCA with primer overlay"),
           ("fig08_primer_T_sweep", "inner-step sweep"), ("fig11_defense_tradeoff", "privacy / utility"),
           ("fig13_sir_before_after", "SIR default vs NIO policy"), ("fig14_policy_convergence", "policy convergence"),
           ("fig15_pareto", "Pareto + grid verification"), ("fig16_time_varying_policy", "time-varying policy"),
           ("fig18_detector_quality", "detector quality → policy"), ("fig01_malmem_dataset", "dataset")]


def tab_results():
    st.subheader("Results (read from results/ and figures/; nothing here is computed live)")
    badge("CACHED: original 3-seed run (results/)", "orange")
    a1 = csv("a1_summary.csv").set_index(["split", "task", "model"])
    b1 = csv("b1_summary.csv").query("task == 'binary' and T == 20 and variant == 'fixed'").set_index("P")
    b3 = csv("b3_summary.csv").query("attacker == 'plain' and P == 16").set_index("defence")
    c1 = csv("c1_main_summary.csv").query("type == 'Spyware' and detector == 'known'").iloc[0]  # RESULTS.md headline row
    k = st.columns(4)
    k[0].metric("4-class RF macro-F1, random → group split",
                f"{a1.loc[('group', '4class', 'RF'), 'macro_f1_mean']:.3f}",
                f"{a1.loc[('group', '4class', 'RF'), 'macro_f1_mean'] - a1.loc[('random', '4class', 'RF'), 'macro_f1_mean']:+.3f}")
    k[1].metric("2-row primer twin accuracy", f"{b1.loc[2, 'primer_accuracy_mean']:.3f}",
                f"{b1.loc[2, 'primer_accuracy_mean'] - b1.loc[2, 'subset_accuracy_mean']:+.3f} vs 2 random real rows")
    k[2].metric("σ = 2 DP: released / twin accuracy",
                f"{b3.loc['dp_sigma=2', 'ref_accuracy_mean']:.3f} / {b3.loc['dp_sigma=2', 'twin_accuracy_mean']:.3f}")
    k[3].metric("peak infection, default → NIO (Spyware, known detector)", f"{c1.peak_pct_mean:.3f}%",
                f"{c1.peak_pct_mean - c1.default_peak_pct_mean:+.2f} pts from {c1.default_peak_pct_mean:.2f}%", delta_color="inverse")
    cols = st.columns(2)
    for i, (f, cap) in enumerate(GALLERY):
        data = figure_bytes(f)
        if data is not None:
            cols[i % 2].image(data, caption=f"{f}: {cap}")


# ------------------------------------------------------------------------------------------------ page
st.title("NIO for Cyber Defense: memory-forensics malware detection (CIC-MalMem-2022)")
st.caption("Live demo. Every LIVE number is computed now on this laptop's CPU and shown next to the original run's "
           "seed-0 value and the 3-seed RESULTS.md value. Anything marked CACHED was not computed now.")
tabs = st.tabs(["1 · Detector (A1)", "2 · Weights → data? (B1)", "3 · Defense (B3)", "4 · Containment policy (C1)", "5 · Results"])
for tab, fn in zip(tabs, [tab_detector, tab_b1, tab_b3, tab_c1, tab_results]):
    with tab:
        guarded(fn)
