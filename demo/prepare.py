"""One-time precompute for the live demo (target < 3 min on a laptop CPU).

Everything uses seed 0 and the group split, with the exact settings of scripts/01, 03, 05 and 06.  The output is a
single pickle in demo/artifacts/ (git-ignored).  After this step the app needs no network and no dataset access.

    python demo/prepare.py          (run from the repo root, or via run_demo.sh / run_demo.bat)
"""
from __future__ import annotations

import os
import pickle
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from src.data_malmem import MALWARE_TYPES, TYPES, load_raw, make_split, transform_rows
from src.leakage import memorised_control, nn_distances, nn_summary, reference_subset
from src.models import make_mlp, param_dict
from src.nio_inverse import Primer, evaluate_params, one_hot, sgd_unroll, train_reference
from src.train import MLP_CFG, classification_metrics, fit_model, make_model
from src.utils import RESULTS

ART = Path(__file__).resolve().parent / "artifacts"
BUNDLE = ART / "bundle.pkl"
SEED = 0
# scripts/03 CFG (B1) and scripts/05 CFG (B3)
LR_INNER, NIO_LR, T_MAIN, NC_CONTROL = 0.5, 0.1, 20, 64
P_BINARY, T_VALUES = [2, 4, 8, 16, 32, 64], [10, 20, 40]


def log(msg, t0):
    print(f"[{time.perf_counter() - t0:6.1f}s] {msg}", flush=True)


def weak_plugin_by_rule() -> tuple[str, pd.DataFrame]:
    """DECISIONS.md: lowest *validation* AUC among plugins with validation AUC > 0.6 (test numbers not used)."""
    ps = pd.read_csv(RESULTS / "a1_plugin_detectors_summary.csv")
    informative = ps[ps.val_AUC_mean > 0.6].sort_values("val_AUC_mean")
    name = str(informative.iloc[0]["plugin"])
    flagged = str(ps.loc[ps.selected_as_weak_detector, "plugin"].iloc[0])
    assert name == flagged, (name, flagged)
    return name, ps[["plugin", "val_AUC_mean"]]


def balanced_subset(y, P, k, rng):
    """Verbatim copy of scripts/03_primer_malmem.balanced_subset (script files are not importable modules)."""
    idx = []
    for i in range(P):
        c = i % k
        pool = np.flatnonzero(y == c)
        idx.append(rng.choice(pool))
    idx = list(dict.fromkeys(idx))
    while len(idx) < P:
        c = len(idx) % k
        cand = rng.choice(np.flatnonzero(y == c))
        if cand not in idx:
            idx.append(cand)
    return np.array(idx)


def replay_b1_subsets(Xva, d, ytr, seed):
    """Replay the numpy RNG stream of scripts/03 for one seed so the random-real-subset baseline uses exactly the
    rows the original run drew for (binary, T=20, P).  Order in the script: control rows (val choice, gaussian
    noise), then binary T=10 for every P, then binary T=20 for every P."""
    rng = np.random.default_rng(seed)
    val_rows = rng.choice(len(Xva), NC_CONTROL, replace=False)   # the "nonmember_rows (val)" null control
    rng.standard_normal((NC_CONTROL, d))
    out = {"val_control_rows": val_rows}
    for T in T_VALUES:
        for P in P_BINARY:
            idx = balanced_subset(ytr, P, 2, rng)
            if T == T_MAIN:
                out[P] = idx
        if T == T_MAIN:
            return out


def train_detector(k, Xtr, ytr, Xva, yva):
    m = make_model("MLP", k, SEED)
    secs = fit_model(m, Xtr, ytr, Xva, yva)
    return m, secs


def cpu_state(m):
    return {n: v.detach().cpu().clone() for n, v in m.model.state_dict().items()}


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    ART.mkdir(parents=True, exist_ok=True)
    df = load_raw()
    log(f"dataset: {len(df)} rows", t0)
    split = make_split(df, "group", SEED)
    feats = split.features
    Xtr, Xva, Xte = split.X_train, split.X_val, split.X_test
    meta_cols = ["Class", "MalwareType", "Family", "Category", "Filename"]
    meta_te = split.meta_test[meta_cols].copy()
    yb = {p: split.y(p, "binary") for p in ("train", "val", "test")}
    y4 = {p: split.y(p, "4class") for p in ("train", "val", "test")}
    log(f"group split seed 0: {len(Xtr)}/{len(Xva)}/{len(Xte)}, {len(feats)} features", t0)

    detectors, live = {}, {}
    # ---- A1: binary + 4-class detectors (scripts/01, group split, MLP_CFG) ----
    m_bin, s = train_detector(2, Xtr, yb["train"], Xva, yb["val"])
    p_bin = m_bin.predict_proba(Xte)
    mb = classification_metrics(yb["test"], p_bin, 2)
    detectors["binary"] = {"state": cpu_state(m_bin), "k": 2, "features": list(range(len(feats)))}
    live["binary"] = {"accuracy": mb["accuracy"], "macro_f1": mb["macro_f1"], "fit_seconds": s,
                      "FPR@0.5": float((p_bin[yb["test"] == 0, 1] >= 0.5).mean())}
    log(f"binary MLP: acc {mb['accuracy']:.5f} ({s:.1f}s)", t0)
    m_4, s = train_detector(4, Xtr, y4["train"], Xva, y4["val"])
    p_4 = m_4.predict_proba(Xte)
    m4 = classification_metrics(y4["test"], p_4, 4)
    detectors["4class"] = {"state": cpu_state(m_4), "k": 4, "features": list(range(len(feats)))}
    live["4class"] = {"accuracy": m4["accuracy"], "macro_f1": m4["macro_f1"], "fit_seconds": s, "confusion": m4["confusion"]}
    log(f"4-class MLP: acc {m4['accuracy']:.5f} macro-F1 {m4['macro_f1']:.5f} ({s:.1f}s)", t0)

    ben_te = (meta_te["Class"] == "Benign").to_numpy()
    scores = {"known": p_bin[:, 1]}

    # ---- A1: leave-one-type-out detectors, one per unseen type (scripts/01) ----
    X_loto = {}
    for unseen in MALWARE_TYPES:
        seen = ["Benign"] + [t for t in MALWARE_TYPES if t != unseen]
        ls = make_split(df, "group", SEED, train_mask_types=seen)
        assert (ls.meta_test["Filename"].to_numpy() == split.meta_test["Filename"].to_numpy()).all()
        m, s = train_detector(2, ls.X_train, ls.y("train", "binary"), ls.X_val, ls.y("val", "binary"))
        p = m.predict_proba(ls.X_test)[:, 1]
        um = (meta_te["MalwareType"] == unseen).to_numpy()
        live[f"loto_{unseen}"] = {
            "unseen_TPR@0.5_test": float((p[um] >= 0.5).mean()),
            "unseen_AUC_test": float(roc_auc_score(np.r_[np.ones(um.sum()), np.zeros(ben_te.sum())], np.r_[p[um], p[ben_te]])),
            "FPR@0.5_test": float((p[ben_te] >= 0.5).mean()), "n_unseen_test": int(um.sum()), "fit_seconds": s}
        detectors[f"loto_{unseen}"] = {"state": cpu_state(m), "k": 2, "features": list(range(len(feats)))}
        X_loto[unseen] = ls.X_test
        scores[f"loto_{unseen}"] = p
        log(f"LOTO unseen={unseen}: TPR {live[f'loto_{unseen}']['unseen_TPR@0.5_test']:.4f} ({s:.1f}s)", t0)

    # ---- A1: weak single-plugin detector, chosen by the DECISIONS.md validation-AUC rule ----
    weak, plugin_table = weak_plugin_by_rule()
    ix = [j for j, f in enumerate(feats) if f.split(".")[0] == weak]
    m, s = train_detector(2, Xtr[:, ix], yb["train"], Xva[:, ix], yb["val"])
    p_val = m.predict_proba(Xva[:, ix])[:, 1]
    p_te = m.predict_proba(Xte[:, ix])[:, 1]
    live[f"plugin_{weak}"] = {"val_AUC": float(roc_auc_score(yb["val"], p_val)),
                              "test_AUC": float(roc_auc_score(yb["test"], p_te)),
                              "test_TPR@0.5": float((p_te[~ben_te] >= 0.5).mean()),
                              "test_FPR@0.5": float((p_te[ben_te] >= 0.5).mean()), "n_features": len(ix), "fit_seconds": s}
    detectors[f"plugin_{weak}"] = {"state": cpu_state(m), "k": 2, "features": ix}
    scores[f"plugin_{weak}"] = p_te
    log(f"weak plugin '{weak}' ({len(ix)} feats): val AUC {live[f'plugin_{weak}']['val_AUC']:.4f} ({s:.1f}s)", t0)

    # ---- C1 score bank (scripts/06 load_bank): malware rows of the type, all benign test rows ----
    bank = {}
    for t in MALWARE_TYPES:
        tm = (meta_te["MalwareType"] == t).to_numpy()
        for det, key in [("known", "known"), ("novel (LOTO)", f"loto_{t}"), (f"plugin:{weak}", f"plugin_{weak}")]:
            sc = scores[key]
            bank[(t, det)] = {"mal": sc[tm].astype(np.float32), "ben": sc[ben_te].astype(np.float32),
                              "detector_AUC": float(roc_auc_score(np.r_[np.ones(tm.sum()), np.zeros(ben_te.sum())],
                                                                  np.r_[sc[tm], sc[ben_te]]))}
    log("score bank built (3 types x 3 detectors)", t0)

    # ---- B1 / B3: theta_0, released reference, DCR reference set, controls, replayed subsets, PCA ----
    d, k = Xtr.shape[1], 2
    cpu = torch.device("cpu")
    model = make_mlp(d, k, SEED, cpu)
    theta0 = param_dict(model)
    Xtr_t, Xte_t, ytr_t = torch.tensor(Xtr), torch.tensor(Xte), torch.tensor(yb["train"])
    tr0 = time.perf_counter()
    theta_ref = train_reference(model, theta0, Xtr_t, ytr_t, k, T_MAIN, LR_INNER)
    ref_secs = time.perf_counter() - tr0
    live["b1_reference"] = {**evaluate_params(model, theta_ref, Xte_t, yb["test"], k), "seconds": ref_secs}
    live["b1_theta0"] = evaluate_params(model, theta0, Xte_t, yb["test"], k)
    log(f"B1 released reference (T=20, lr 0.5): acc {live['b1_reference']['accuracy']:.5f} ({ref_secs:.2f}s)", t0)

    S_idx = reference_subset(len(Xtr), len(Xte), SEED)
    X_S = Xtr[S_idx]
    controls = {}
    for name, sd in [("near-copies sd=0.005 (train)", 0.005), ("perturbed copies sd=0.05 (train)", 0.05)]:
        pts = memorised_control(X_S, NC_CONTROL, SEED, sd)
        controls[name] = nn_summary(*nn_distances(pts, X_S, Xte))
    subsets = replay_b1_subsets(Xva, d, yb["train"], SEED)
    val_rows = subsets.pop("val_control_rows")
    controls["nonmember_rows (val)"] = nn_summary(*nn_distances(Xva[val_rows], X_S, Xte))
    for P, idx in subsets.items():
        sp = sgd_unroll(model, theta0, Xtr_t[idx], one_hot(ytr_t[idx], k), T_MAIN, LR_INNER)
        live[f"b1_subset_P{P}"] = evaluate_params(model, sp, Xte_t, yb["test"], k)["accuracy"]
        noise = Primer(P, d, k, SEED)
        npar = sgd_unroll(model, theta0, noise.x.detach(), noise.labels(), T_MAIN, LR_INNER)
        live[f"b1_noise_P{P}"] = evaluate_params(model, npar, Xte_t, yb["test"], k)["accuracy"]
    log("B1 baselines (replayed seed-0 subsets, noise primer) + DCR controls", t0)

    # PCA exactly as src.leakage.pca_projection (seed 0): fit on train, 4,000-row display sample
    pca = PCA(n_components=2, random_state=SEED).fit(Xtr)
    show = np.random.default_rng(SEED).choice(len(Xtr), size=4000, replace=False)
    pca_real = pca.transform(Xtr[show])

    bundle = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "env": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                "platform": platform.platform(), "cuda": torch.cuda.is_available()},
        "features": feats, "types": TYPES, "malware_types": MALWARE_TYPES, "weak_plugin": weak,
        "plugin_val_auc": plugin_table.to_dict("records"),
        "scaler": {"mean": split.scaler.mean_, "scale": split.scaler.scale_},
        "X_train": Xtr, "y_train": yb["train"], "X_test": Xte, "y_test_binary": yb["test"], "y_test_4class": y4["test"],
        "meta_test": meta_te.reset_index(drop=True), "X_test_loto": X_loto,
        "detectors": detectors, "test_scores": scores, "bank": bank,
        "theta0": theta0, "theta_ref": theta_ref, "S_idx": S_idx, "controls": controls,
        "subset_idx": subsets,
        "pca": {"mean": pca.mean_, "components": pca.components_, "explained": pca.explained_variance_ratio_.tolist(),
                "real_xy": pca_real, "real_label": yb["train"][show]},
        "live": live, "mlp_cfg": MLP_CFG,
    }
    with open(BUNDLE, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    log(f"wrote {BUNDLE.relative_to(ROOT)} ({BUNDLE.stat().st_size / 1e6:.1f} MB)", t0)


if __name__ == "__main__":
    main()
