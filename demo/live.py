"""Thin live wrappers around src/ for the demo app.  Nothing in src/ is modified: these functions repeat the exact
loops of src.nio_inverse.run_nio and src.nio_input.optimize_fixed, adding only a progress callback, and otherwise
call src functions directly."""
from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.func import functional_call

from src.models import make_mlp
from src.nio_input import DEFAULTS, ScoreBank, objective, trajectories
from src.nio_inverse import Primer, sgd_unroll, train_reference, weight_match_loss

BUNDLE = Path(__file__).resolve().parent / "artifacts" / "bundle.pkl"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SEED = 0
B1 = {"T": 20, "lr_inner": 0.5, "nio_lr": 0.1}                  # scripts/03 and 05
B3 = {"dp_clip": 1.0, "dp_lot": 256, "P": 16, "iters": 300}     # scripts/05
C1_LAMS = [0.01, 0.02, 0.05, 0.1, 0.2]                          # scripts/06
C1_MUS = [0.1, 0.5, 1.0, 2.0]
C1_QS = [0.1, 0.25, 0.5, 0.75, 0.9, 1.0]

torch.set_num_threads(min(4, os.cpu_count() or 1))


def load_bundle() -> dict:
    with open(BUNDLE, "rb") as f:
        return pickle.load(f)


def detector_model(det: dict) -> torch.nn.Module:
    m = make_mlp(len(det["features"]), det["k"], SEED)
    m.load_state_dict(det["state"])
    m.eval()
    return m


@torch.no_grad()
def predict_proba(model: torch.nn.Module, X: np.ndarray) -> np.ndarray:
    return F.softmax(model(torch.as_tensor(X, dtype=torch.float32)), dim=-1).numpy()


# ------------------------------------------------------------------------------------------------ B1 / B3
# === [SEGMENT 6A: DEMO LIVE B1/B3 NIO] Live wrapper around src.nio_inverse.run_nio with Streamlit progress callback ===
def run_nio_live(model, theta0, theta_ref, d, k, P, T, lr_inner, iters, nio_lr, seed=SEED, callback=None, every=10):
    """Same loop as src.nio_inverse.run_nio (fixed balanced labels), plus `callback(it, losses)` every `every`
    iterations.  Adam on the primer only; the twin is always T unrolled SGD steps on the primer."""
    primer = Primer(P, d, k, seed, False)
    opt = torch.optim.Adam(primer.parameters(), lr=nio_lr)
    losses = []
    t0 = time.perf_counter()
    for it in range(iters):
        params = sgd_unroll(model, theta0, primer.x, primer.labels(), T, lr_inner, create_graph=True)
        loss = weight_match_loss(params, theta_ref, theta0, normalize=True)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if callback is not None and ((it + 1) % every == 0 or it == iters - 1):
            callback(it + 1, losses)
    secs = time.perf_counter() - t0
    x = primer.x.detach().clone()
    y = primer.labels().detach().clone()
    params = sgd_unroll(model, theta0, x, y, T, lr_inner, create_graph=False)
    final = float(weight_match_loss(params, theta_ref, theta0, normalize=True))
    return {"x": x, "y": y, "losses": losses, "final_loss": final, "seconds": secs, "n_tensors": len(theta_ref),
            "params": params}


# === [SEGMENT 6B: DEMO LIVE B3 DP REFERENCE] Calls src.nio_inverse.train_reference with user-chosen sigma ===
def dp_reference(model, theta0, Xtr, ytr, sigma: float, T=B1["T"], lr=B1["lr_inner"]):
    return train_reference(model, theta0, Xtr, ytr, 2, T, lr, dp_sigma=float(sigma), clip_norm=B3["dp_clip"],
                           lot_size=B3["dp_lot"], seed=SEED)


@torch.no_grad()
def loss_mia_auc(model, params, X_in, y_in, X_out, y_out) -> float:
    """Copy of scripts/05_primer_defense.loss_mia_auc (loss-threshold membership inference)."""
    li = F.cross_entropy(functional_call(model, params, (X_in,)), y_in, reduction="none").numpy()
    lo = F.cross_entropy(functional_call(model, params, (X_out,)), y_out, reduction="none").numpy()
    return float(roc_auc_score(np.r_[np.ones(len(li)), np.zeros(len(lo))], -np.r_[li, lo]))


def mia_member_rows(n_train: int, n_test: int, seed=SEED) -> np.ndarray:
    """scripts/05: the first draw of default_rng(seed) picks the member rows."""
    return np.random.default_rng(seed).choice(n_train, size=n_test, replace=False)


# ------------------------------------------------------------------------------------------------ C1
def make_bank(entry: dict) -> ScoreBank:
    return ScoreBank([entry["mal"]], [entry["ben"]])


def evaluate_policy(x, bank: ScoreBank, lam, mu, q=1.0, c=DEFAULTS) -> dict:
    """Objective parts and S/I/R trajectories for one policy x = (x1, x2, tau)."""
    xt = torch.tensor([list(map(float, x))], dtype=torch.float32)
    idx = torch.arange(1)
    with torch.no_grad():
        loss, parts = objective(xt, bank, idx, lam, mu, c, q, return_parts=True)
    S, I, R = trajectories(xt.numpy(), bank, idx, c, q)
    out = {k: float(v[0]) for k, v in parts.items()}
    out.update({"loss": float(loss[0]), "S": S[0], "I": I[0], "R": R[0]})
    return out


# === [SEGMENT 6C: DEMO LIVE C1 POLICY NIO] Live wrapper around src.nio_input.optimize_fixed with progress callback ===
def optimize_live(bank: ScoreBank, lam, mu, q=1.0, c=DEFAULTS, callback=None, every=10):
    """Same loop as src.nio_input.optimize_fixed for one configuration (z init 0, Adam lr 0.05, 300 iterations),
    plus `callback(it, hist_x, hist_loss)` every `every` iterations."""
    idx = torch.arange(1)
    z = torch.nn.Parameter(torch.full((1, 3), float(c["z_init"])))
    opt = torch.optim.Adam([z], lr=c["adam_lr"])
    hx, hl = [], []
    t0 = time.perf_counter()
    for it in range(c["iters"]):
        x = torch.sigmoid(z)
        loss = objective(x, bank, idx, lam, mu, c, q)
        opt.zero_grad(); loss.sum().backward(); opt.step()
        hx.append(x.detach().numpy()[0].copy()); hl.append(float(loss.detach()[0]))
        if callback is not None and ((it + 1) % every == 0 or it == c["iters"] - 1):
            callback(it + 1, hx, hl)
    secs = time.perf_counter() - t0
    with torch.no_grad():
        x = torch.sigmoid(z).numpy()[0]
    return {"x": x, "hist_x": np.array(hx), "hist_loss": np.array(hl), "seconds": secs}
