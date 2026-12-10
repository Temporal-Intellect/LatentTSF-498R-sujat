"""
Part 1: Zero-Training Structural Representation-Learning Audit of Official LatentTSF.

Audits three foundational representation-learning claims of LatentTSF across
6 official shipped pretrained AutoEncoders (ETTh1, ETTh2, exchange_rate,
weather, electricity, traffic):

  Audit A — The Positive-Orthant TTC & Effective-Rank Illusion:
    Compares (1) Raw Observations X, (2) Untrained Random 2-Layer ReLU MLP
    (exact same C -> d_ff -> D architecture, zero training), and (3) Official
    Pretrained LatentTSF AE on:
      - Uncentered TTC: E[cos(u_t, u_{t+1})]  (LatentTSF paper Table 3 metric)
      - Random-Pair Cosine Baseline: E[cos(u_t, u_{perm(t)})]  (cone offset floor)
      - Centered TTC: E[cos(u_t - mean(u), u_{t+1} - mean(u))]
      - Effective Rank (uncentered vs mean-centered SVD) and Dead Channel %.

  Audit B — Non-Stationarity & OOD AE Reconstruction Collapse:
    Measures official frozen AE reconstruction MSE & MAE separately on continuous
    Train, Validation, and Test splits (test/train degradation ratio), plus
    shift-equivariance sensitivity under covariate mean shifts (+1, +2, +3 std).

  Audit C — Intrinsic Linear Dynamical Predictability (Koopman Probe):
    Fits leak-free closed-form linear transition operators u_t -> u_{t+tau}
    (tau in {1, 24, 96}) on Train (alpha tuned on Val) and compares decoded
    Test observation MSE across:
      (1) Direct Linear in Observation Space (X_t -> X_{t+tau})
      (2) Random ReLU Lift + Linear Readout (untrained ReLU features -> X_{t+tau})
      (3) Official Pretrained AE Koopman + Frozen Decoder D(K_tau Z_t + b)
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from my_AE import AutoEncoder
from my_utils import acquire_device, get_data, set_seed


def make_dummy_args(cfg: dict, gpu_type: str = "cuda"):
    ns = argparse.Namespace(
        task_name="long_term_forecast",
        is_training=0,
        model_id="audit",
        model="DLinear",
        data=cfg["data_name"],
        root_path=cfg["root_path"],
        data_path=cfg["data_path"],
        features="M",
        target="OT",
        freq="h",
        embed="timeF",
        seasonal_patterns="Monthly",
        seq_len=720,
        label_len=0,
        pred_len=96,
        step=1,
        enc_in=cfg["enc_in"],
        dec_in=cfg["enc_in"],
        c_out=cfg["enc_in"],
        d_model=cfg["d_model"],
        d_ff=cfg["d_ff"],
        ae_type="MLP",
        augmentation_ratio=0,
        batch_size=256,
        num_workers=0,
        use_gpu=True,
        gpu=0,
        gpu_type=gpu_type,
        use_multi_gpu=False,
        devices="0",
    )
    return ns


def extract_continuous_splits(args):
    """
    Return exact non-overlapping chronological 2D numpy arrays (float32):
      X_train: (T_tr, C), X_val: (T_va, C), X_test: (T_te, C)
    Note: TSLib val/test datasets prepend `seq_len` context rows to `data_x`,
    so slicing `[args.seq_len:]` extracts strictly held-out chronological rows.
    """
    tr_set, _ = get_data(args, flag="train")
    va_set, _ = get_data(args, flag="val")
    te_set, _ = get_data(args, flag="test")

    X_tr = np.asarray(tr_set.data_x, dtype=np.float32)
    X_va = np.asarray(va_set.data_x[args.seq_len :], dtype=np.float32)
    X_te = np.asarray(te_set.data_x[args.seq_len :], dtype=np.float32)
    return X_tr, X_va, X_te


@torch.no_grad()
def batched_encode(ae: nn.Module, X_np: np.ndarray, device, batch_size: int = 8192) -> np.ndarray:
    outs = []
    for s in range(0, X_np.shape[0], batch_size):
        xb = torch.from_numpy(X_np[s : s + batch_size]).float().to(device)
        outs.append(ae.encode(xb).cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def batched_decode(ae: nn.Module, Z_np: np.ndarray, device, batch_size: int = 8192) -> np.ndarray:
    outs = []
    for s in range(0, Z_np.shape[0], batch_size):
        zb = torch.from_numpy(Z_np[s : s + batch_size]).float().to(device)
        outs.append(ae.decode(zb).cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def batched_recon_metrics(ae: nn.Module, X_np: np.ndarray, device) -> dict:
    Z = batched_encode(ae, X_np, device)
    X_hat = batched_decode(ae, Z, device)
    diff = X_hat - X_np
    return {
        "mse": float(np.mean(diff ** 2)),
        "mae": float(np.mean(np.abs(diff))),
        "max_abs": float(np.max(np.abs(diff))),
    }


def compute_effective_rank(U: np.ndarray, center: bool) -> float:
    X = U.astype(np.float64)
    if center:
        X = X - X.mean(axis=0, keepdims=True)
    # Subsample if huge, though T <= 15000 so thin SVD is < 50ms
    s = np.linalg.svd(X, full_matrices=False, compute_uv=False)
    s_sum = float(np.sum(s))
    if s_sum <= 1e-12:
        return 0.0
    p = s / s_sum
    p = np.clip(p, 1e-12, 1.0)
    return float(np.exp(-np.sum(p * np.log(p))))


def compute_geometry_metrics(U_test: np.ndarray, U_train_mean: np.ndarray, rng: np.random.Generator) -> dict:
    """Compute uncentered/centered TTC, random-pair cosine floor, ERank, and dead channels."""
    U = torch.from_numpy(U_test).float()
    T, D = U.shape

    # Uncentered TTC & random-pair cosine baseline
    ttc_uncentered = float(F.cosine_similarity(U[:-1], U[1:], dim=-1).mean().item())
    perm = torch.from_numpy(rng.permutation(T)).long()
    rand_pair_cos = float(F.cosine_similarity(U, U[perm], dim=-1).mean().item())

    # Mean-cone alignment: cos(u_t, mean(u))
    mu_self = U.mean(dim=0, keepdim=True)
    if float(torch.linalg.norm(mu_self).item()) > 1e-12:
        cone_cos = float(F.cosine_similarity(U, mu_self.expand_as(U), dim=-1).mean().item())
    else:
        cone_cos = 0.0

    # Centered TTC (using test self-mean and using leak-free train mean)
    Uc_self = U - mu_self
    ttc_centered_self = float(F.cosine_similarity(Uc_self[:-1], Uc_self[1:], dim=-1).mean().item())
    rand_pair_cos_centered = float(F.cosine_similarity(Uc_self, Uc_self[perm], dim=-1).mean().item())

    mu_tr = torch.from_numpy(U_train_mean).float()
    Uc_train = U - mu_tr
    ttc_centered_train = float(F.cosine_similarity(Uc_train[:-1], Uc_train[1:], dim=-1).mean().item())

    stds = np.std(U_test, axis=0)
    dead_mask = stds < 1e-6

    erank_uncentered = compute_effective_rank(U_test, center=False)
    erank_centered = compute_effective_rank(U_test, center=True)

    return {
        "dim": int(D),
        "n_dead_channels": int(dead_mask.sum()),
        "frac_dead_channels": float(dead_mask.mean()),
        "ttc_uncentered": ttc_uncentered,
        "random_pair_cos_uncentered": rand_pair_cos,
        "ttc_net_over_random_cone": float(ttc_uncentered - rand_pair_cos),
        "mean_cone_cos": cone_cos,
        "ttc_centered_self": ttc_centered_self,
        "ttc_centered_train_mean": ttc_centered_train,
        "random_pair_cos_centered": rand_pair_cos_centered,
        "erank_uncentered": erank_uncentered,
        "erank_centered": erank_centered,
        "erank_centered_ratio": float(erank_centered / D),
    }


def fit_ridge_map(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    Y_va: np.ndarray,
    alphas=(1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3),
):
    x_mean = X_tr.mean(axis=0, keepdims=True)
    y_mean = Y_tr.mean(axis=0, keepdims=True)
    Xc_tr = X_tr.astype(np.float64) - x_mean
    Yc_tr = Y_tr.astype(np.float64) - y_mean
    Xc_va = X_va.astype(np.float64) - x_mean

    XtX = Xc_tr.T @ Xc_tr
    XtY = Xc_tr.T @ Yc_tr
    eye = np.eye(X_tr.shape[1], dtype=np.float64)

    best_mse = float("inf")
    best_W = None
    best_a = alphas[0]
    for a in alphas:
        W = np.linalg.solve(XtX + a * eye, XtY)
        pred_va = Xc_va @ W + y_mean
        mse = float(np.mean((Y_va - pred_va) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_W = W
            best_a = float(a)
    return best_W, x_mean, y_mean, best_a


def apply_ridge_map(W, x_mean, y_mean, X: np.ndarray) -> np.ndarray:
    return ((X.astype(np.float64) - x_mean) @ W + y_mean).astype(np.float32)


def run_audit_for_dataset(ds_key: str, cfg: dict, gpu_type: str = "cuda"):
    args = make_dummy_args(cfg, gpu_type=gpu_type)
    device = acquire_device(args)
    X_tr, X_va, X_te = extract_continuous_splits(args)

    # Load official pretrained AE
    ae_off = AutoEncoder(args).float().to(device)
    ae_off.load_state_dict(torch.load(cfg["ae_path"], map_location=device))
    ae_off.eval()

    rng = np.random.default_rng(42)

    # --- Audit A: Geometry (Raw Obs vs Untrained Random ReLU MLP vs Official AE) ---
    geom_obs = compute_geometry_metrics(X_te, X_tr.mean(axis=0, keepdims=True), rng)

    Z_tr_off = batched_encode(ae_off, X_tr, device)
    Z_va_off = batched_encode(ae_off, X_va, device)
    Z_te_off = batched_encode(ae_off, X_te, device)
    geom_off = compute_geometry_metrics(Z_te_off, Z_tr_off.mean(axis=0, keepdims=True), rng)

    # Average over 3 untrained random ReLU MLPs with identical architecture
    rand_geoms = []
    Z_tr_rand0 = Z_va_rand0 = Z_te_rand0 = None
    for r_seed in (101, 102, 103):
        set_seed(r_seed)
        ae_rand = AutoEncoder(args).float().to(device)
        ae_rand.eval()
        z_tr_r = batched_encode(ae_rand, X_tr, device)
        z_te_r = batched_encode(ae_rand, X_te, device)
        if r_seed == 101:
            Z_tr_rand0 = z_tr_r
            Z_va_rand0 = batched_encode(ae_rand, X_va, device)
            Z_te_rand0 = z_te_r
        rand_geoms.append(compute_geometry_metrics(z_te_r, z_tr_r.mean(axis=0, keepdims=True), rng))

    geom_rand_avg = {
        k: (
            int(round(np.mean([g[k] for g in rand_geoms])))
            if isinstance(rand_geoms[0][k], int)
            else float(np.mean([g[k] for g in rand_geoms]))
        )
        for k in rand_geoms[0]
    }

    # --- Audit B: Train / Val / Test OOD Reconstruction Drift & Shift Sensitivity ---
    rec_tr = batched_recon_metrics(ae_off, X_tr, device)
    rec_va = batched_recon_metrics(ae_off, X_va, device)
    rec_te = batched_recon_metrics(ae_off, X_te, device)

    # Distributional mean/std shift between train and test in raw Standardized coordinates
    te_mean_abs_shift = float(np.mean(np.abs(X_te.mean(axis=0))))  # X_tr has mean ~ 0, std ~ 1
    te_max_abs_shift = float(np.max(np.abs(X_te.mean(axis=0))))
    te_std_ratio_med = float(np.median(np.std(X_te, axis=0)))

    shift_sensitivity = {}
    for shift in (0.0, 1.0, 2.0, 3.0):
        X_shifted = X_te + shift
        m = batched_recon_metrics(ae_off, X_shifted, device)
        shift_sensitivity[f"shift_plus_{shift}std_mse"] = m["mse"]

    # --- Audit C: Multi-Step Linear Dynamical Predictability (Koopman Probe) ---
    koopman_probe = {}
    for tau in (1, 24, 96):
        # 1. Direct linear map in Observation Space: X_t -> X_{t+tau}
        W_x, xm_x, ym_x, _ = fit_ridge_map(X_tr[:-tau], X_tr[tau:], X_va[:-tau], X_va[tau:])
        pred_x_obs = apply_ridge_map(W_x, xm_x, ym_x, X_te[:-tau])
        mse_obs_lin = float(np.mean((X_te[tau:] - pred_x_obs) ** 2))

        # 2. Untrained Random ReLU Lift -> Linear Readout to X_{t+tau}
        W_r, xm_r, ym_r, _ = fit_ridge_map(Z_tr_rand0[:-tau], X_tr[tau:], Z_va_rand0[:-tau], X_va[tau:])
        pred_x_rand = apply_ridge_map(W_r, xm_r, ym_r, Z_te_rand0[:-tau])
        mse_rand_lift = float(np.mean((X_te[tau:] - pred_x_rand) ** 2))

        # 3a. Official Latent Koopman Z_t -> Z_{t+tau}, then frozen Decoder D(Z_hat)
        W_z, xm_z, ym_z, _ = fit_ridge_map(Z_tr_off[:-tau], Z_tr_off[tau:], Z_va_off[:-tau], Z_va_off[tau:])
        pred_z_off = apply_ridge_map(W_z, xm_z, ym_z, Z_te_off[:-tau])
        pred_x_from_koop = batched_decode(ae_off, pred_z_off, device)
        mse_off_koop_decode = float(np.mean((X_te[tau:] - pred_x_from_koop) ** 2))

        # 3b. Official Latent Z_t -> Direct Linear Readout to X_{t+tau}
        W_zo, xm_zo, ym_zo, _ = fit_ridge_map(Z_tr_off[:-tau], X_tr[tau:], Z_va_off[:-tau], X_va[tau:])
        pred_x_off_lin = apply_ridge_map(W_zo, xm_zo, ym_zo, Z_te_off[:-tau])
        mse_off_direct_readout = float(np.mean((X_te[tau:] - pred_x_off_lin) ** 2))

        koopman_probe[f"tau_{tau}"] = {
            "obs_linear_mse": mse_obs_lin,
            "untrained_random_relu_lift_mse": mse_rand_lift,
            "official_ae_koopman_then_decode_mse": mse_off_koop_decode,
            "official_ae_linear_readout_mse": mse_off_direct_readout,
        }

    return {
        "dataset": ds_key,
        "C": cfg["enc_in"],
        "D": cfg["d_model"],
        "split_lengths": {"train": int(X_tr.shape[0]), "val": int(X_va.shape[0]), "test": int(X_te.shape[0])},
        "audit_A_geometry_and_ttc_illusion": {
            "raw_obs": geom_obs,
            "untrained_random_relu_mlp": geom_rand_avg,
            "official_pretrained_ae": geom_off,
        },
        "audit_B_nonstationarity_and_ood_recon": {
            "train_recon": rec_tr,
            "val_recon": rec_va,
            "test_recon": rec_te,
            "test_over_train_mse_ratio": float(rec_te["mse"] / max(rec_tr["mse"], 1e-12)),
            "test_mean_abs_drift_in_train_stds": te_mean_abs_shift,
            "test_max_channel_drift_in_train_stds": te_max_abs_shift,
            "test_median_std_in_train_stds": te_std_ratio_med,
            "covariate_shift_sensitivity_mse": shift_sensitivity,
        },
        "audit_C_koopman_linear_predictability": koopman_probe,
    }
