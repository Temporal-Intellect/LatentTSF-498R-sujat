"""
Diagnostic Suite (Tests 1 and 4) for LatentTSF Residuals.

Evaluates whether frozen LatentTSF leaves structured, exploitable residuals in
both latent space (R_Z = Z_Y - Z_pred) and observation space (R_Y = Y - D(Z_pred)):

  Test 1 — Autocorrelation (White-Noise Null Rejection):
    - Ljung-Box p-values (lags 6, 12, 24) and ACF(1..24) on:
        (a) 1-step-ahead errors (h=1 across consecutive origins; zero horizon overlap)
        (b) non-overlapping concatenated forecast blocks (origins spaced by pred_len)
        (c) non-overlapping origin-spaced block-mean and terminal-step (h=H) errors
    - Verified against an i.i.d. Gaussian white-noise control of identical shape.

  Test 4 — Latent-to-Observation Bridge (Specific to LatentTSF):
    - AE reconstruction floor MSE/MAE(D(Z_Y), Y) vs forecast MSE/MAE(Y_pred, Y)
      and oracle interpolation curve D(Z_pred + eta * R_Z).
    - Exact analytical decoder Jacobian J_D(Z_pred) (verified against autograd),
      singular value spectrum, condition number kappa(J_D), effective rank,
      ReLU hyperplane margin, and local linearization error.
    - Subspace energy projection of total R_Z and leak-free Ridge-predicted R_Z_hat
      onto row(J_D) vs ker(J_D), compared against isotropic baseline min(C, D)/D.
    - Adjoint alignment check <J_D^T R_Y, R_Z_hat> and actual decoded MSE change
      when stepping along R_Z_hat through the frozen nonlinear decoder.
    - Latent scale & ReLU orthant sparsity / clamping profile.
"""

import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2
import torch
import torch.nn as nn
import torch.nn.functional as F

from my_AE import get_autoencoder
from my_train import build_dec_inp_latent, encoder_decode, encoder_encode, unwrap
from my_utils import acquire_device, get_data, model_dict, set_seed


# ---------------------------------------------------------------------------
# Test 1: Autocorrelation & Ljung-Box (pure numpy/scipy, overlap-safe)
# ---------------------------------------------------------------------------

def compute_acf_and_ljungbox(series_2d: np.ndarray, max_lag: int = 24, eval_lags=(6, 12, 24)):
    """
    Compute per-channel ACF(1..max_lag) and Ljung-Box statistics/p-values.

    Args:
        series_2d: shape (N, C_or_D) chronological residual matrix.
        max_lag: maximum lag for ACF.
        eval_lags: tuple of lag horizons K at which to evaluate Ljung-Box Q(K).
    """
    n, n_ch = series_2d.shape
    eff_max_lag = min(int(max_lag), max(1, (n - 2) // 2))
    eff_eval_lags = [k for k in eval_lags if k <= eff_max_lag]
    if not eff_eval_lags:
        eff_eval_lags = [eff_max_lag]

    acf_all = np.full((n_ch, eff_max_lag), np.nan, dtype=np.float64)
    lb_stats = {k: [] for k in eff_eval_lags}
    lb_pvals = {k: [] for k in eff_eval_lags}
    dead_channels = 0

    for ch in range(n_ch):
        x = series_2d[:, ch].astype(np.float64)
        xc = x - np.mean(x)
        denom = float(np.dot(xc, xc))
        if denom <= 1e-12:
            dead_channels += 1
            continue
        rhos = np.empty(eff_max_lag, dtype=np.float64)
        for lag in range(1, eff_max_lag + 1):
            rhos[lag - 1] = float(np.dot(xc[lag:], xc[:-lag]) / denom)
        acf_all[ch] = rhos

        for k in eff_eval_lags:
            lags_arr = np.arange(1, k + 1, dtype=np.float64)
            q_stat = float(n * (n + 2) * np.sum((rhos[:k] ** 2) / (n - lags_arr)))
            p_val = float(chi2.sf(q_stat, df=k))
            lb_stats[k].append(q_stat)
            lb_pvals[k].append(p_val)

    active_ch = n_ch - dead_channels
    valid_acf = acf_all[~np.isnan(acf_all[:, 0])] if active_ch > 0 else np.zeros((0, eff_max_lag))

    def _acf_summary(lag_1idx):
        if active_ch == 0 or lag_1idx > eff_max_lag:
            return None
        vals = np.abs(valid_acf[:, lag_1idx - 1])
        return {
            "mean_abs": float(np.mean(vals)),
            "median_abs": float(np.median(vals)),
            "max_abs": float(np.max(vals)),
        }

    lb_summary = {}
    for k in eff_eval_lags:
        pvals = np.array(lb_pvals[k], dtype=np.float64)
        qvals = np.array(lb_stats[k], dtype=np.float64)
        if len(pvals) == 0:
            lb_summary[f"lag_{k}"] = None
        else:
            lb_summary[f"lag_{k}"] = {
                "frac_p_lt_0.05": float(np.mean(pvals < 0.05)),
                "frac_p_lt_1e-6": float(np.mean(pvals < 1e-6)),
                "median_p": float(np.median(pvals)),
                "min_p": float(np.min(pvals)),
                "median_Q": float(np.median(qvals)),
                "mean_Q": float(np.mean(qvals)),
            }

    mean_abs_acf_curve = (
        [float(v) for v in np.mean(np.abs(valid_acf), axis=0)] if active_ch > 0 else []
    )

    return {
        "n_samples": int(n),
        "n_channels": int(n_ch),
        "n_active_channels": int(active_ch),
        "n_dead_channels": int(dead_channels),
        "max_lag": int(eff_max_lag),
        "acf_lag_1": _acf_summary(1),
        "acf_lag_6": _acf_summary(6),
        "acf_lag_12": _acf_summary(12),
        "acf_lag_24": _acf_summary(24),
        "mean_abs_acf_curve": mean_abs_acf_curve,
        "ljung_box": lb_summary,
    }


def run_test1_autocorrelation(R_Z: np.ndarray, R_Y: np.ndarray, pred_len: int, seed: int = 42):
    """
    Run Test 1 on both R_Z (N, H, D) and R_Y (N, H, C) with stride-1 test origins.
    """
    rng = np.random.default_rng(seed)

    def _analyze_space(R: np.ndarray):
        n_win, h_len, dim = R.shape
        # (a) Strict 1-step-ahead errors (zero horizon overlap across origins)
        h1_series = R[:, 0, :]
        res_h1 = compute_acf_and_ljungbox(h1_series, max_lag=24, eval_lags=(6, 12, 24))

        # White-noise control of exact same shape as h1_series
        wn = rng.standard_normal(size=h1_series.shape)
        res_wn = compute_acf_and_ljungbox(wn, max_lag=24, eval_lags=(6, 12, 24))

        # (b) Non-overlapping concatenated forecast blocks (origins 0, H, 2H, ...)
        blocks = R[0::h_len]  # (n_blocks, H, dim)
        n_blocks = blocks.shape[0]
        concat_series = blocks.reshape(-1, dim)
        res_concat = compute_acf_and_ljungbox(concat_series, max_lag=24, eval_lags=(6, 12, 24))

        # (c) Strictly non-overlapping block-level series (block mean and terminal step h=H)
        if n_blocks >= 6:
            block_lag = min(10, max(1, n_blocks // 3))
            block_eval = sorted(set([min(3, block_lag), min(6, block_lag), block_lag]))
            res_block_mean = compute_acf_and_ljungbox(
                blocks.mean(axis=1), max_lag=block_lag, eval_lags=tuple(block_eval)
            )
            res_block_last = compute_acf_and_ljungbox(
                blocks[:, -1, :], max_lag=block_lag, eval_lags=tuple(block_eval)
            )
        else:
            res_block_mean = {"skipped": f"too_few_nonoverlap_blocks ({n_blocks})"}
            res_block_last = {"skipped": f"too_few_nonoverlap_blocks ({n_blocks})"}

        return {
            "shape": [int(n_win), int(h_len), int(dim)],
            "n_nonoverlap_blocks": int(n_blocks),
            "h1_errors": res_h1,
            "nonoverlap_concat": res_concat,
            "nonoverlap_block_mean": res_block_mean,
            "nonoverlap_h_last": res_block_last,
            "white_noise_control_h1": res_wn,
        }

    return {
        "latent_RZ": _analyze_space(R_Z),
        "obs_RY": _analyze_space(R_Y),
    }


# ---------------------------------------------------------------------------
# Test 4: Latent-to-Observation Bridge (AE floor, Jacobian, Subspace, Ridge)
# ---------------------------------------------------------------------------

def get_mlp_decoder_weights(encoder):
    """Extract (W1, b1, W2, b2) from AutoEncoder.decoder (2-layer ReLU MLP)."""
    enc = unwrap(encoder)
    dec = enc.decoder
    if not (
        isinstance(dec, nn.Sequential)
        and len(dec) == 3
        and isinstance(dec[0], nn.Linear)
        and isinstance(dec[1], nn.ReLU)
        and isinstance(dec[2], nn.Linear)
    ):
        raise ValueError(f"Expected 2-layer ReLU MLP decoder, got: {dec}")
    W1 = dec[0].weight.detach()  # (d_ff, D)
    b1 = dec[0].bias.detach()    # (d_ff,)
    W2 = dec[2].weight.detach()  # (C, d_ff)
    b2 = dec[2].bias.detach()    # (C,)
    return W1, b1, W2, b2


def analytical_decoder_jacobian(Z_flat: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor, W2: torch.Tensor):
    """
    Exact Jacobian J_D(z) = W2 @ diag(1_{W1 z + b1 > 0}) @ W1.
    Z_flat: (M, D) -> J: (M, C, D), relu_margin: (M,)
    """
    pre = Z_flat @ W1.T + b1  # (M, d_ff)
    mask = (pre > 0).to(Z_flat.dtype)
    # Distance to nearest decoder ReLU hyperplane: min_j |w1_j^T z + b1_j| / ||w1_j||_2
    w1_norms = torch.linalg.norm(W1, dim=1).clamp_min(1e-12)  # (d_ff,)
    margins = (pre.abs() / w1_norms.unsqueeze(0)).min(dim=1).values  # (M,)
    J = torch.einsum("cf,mf,fd->mcd", W2, mask, W1)
    return J, margins


def verify_jacobian_against_autograd(encoder, Z_sample: torch.Tensor):
    """Runtime check that analytical Jacobian matches torch.autograd.functional.jacobian."""
    W1, b1, W2, _ = get_mlp_decoder_weights(encoder)
    enc = unwrap(encoder)
    z_sub = Z_sample[:4].detach().clone()
    J_ana, _ = analytical_decoder_jacobian(z_sub, W1, b1, W2)
    max_err = 0.0
    for idx in range(z_sub.shape[0]):
        zi = z_sub[idx]
        J_auto = torch.autograd.functional.jacobian(lambda z: enc.decode(z.unsqueeze(0)).squeeze(0), zi)
        err = float((J_ana[idx] - J_auto).abs().max().item())
        max_err = max(max_err, err)
    assert max_err < 1e-4, f"Analytical Jacobian mismatch vs autograd: max_err={max_err}"
    return max_err


def fit_leakfree_latent_ridge(
    Z_pred_train: np.ndarray,
    R_Z_train: np.ndarray,
    Z_pred_val: np.ndarray,
    R_Z_val: np.ndarray,
    alphas=(1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4),
    max_fit_rows: int = 100000,
):
    """
    Fit closed-form per-step Ridge probe Z_pred (D) -> R_Z (D) strictly on train,
    select alpha on val, and return (W_aug, best_alpha, val_r2).
    """
    D = Z_pred_train.shape[-1]
    X_tr = Z_pred_train.reshape(-1, D).astype(np.float64)
    Y_tr = R_Z_train.reshape(-1, D).astype(np.float64)
    if X_tr.shape[0] > max_fit_rows:
        stride = max(1, X_tr.shape[0] // max_fit_rows)
        X_tr = X_tr[::stride]
        Y_tr = Y_tr[::stride]

    X_va = Z_pred_val.reshape(-1, D).astype(np.float64)
    Y_va = R_Z_val.reshape(-1, D).astype(np.float64)
    if X_va.shape[0] > max_fit_rows:
        stride = max(1, X_va.shape[0] // max_fit_rows)
        X_va = X_va[::stride]
        Y_va = Y_va[::stride]

    # Center X and Y using train means (intercept absorbed cleanly, no penalty on bias)
    x_mean = X_tr.mean(axis=0, keepdims=True)
    y_mean = Y_tr.mean(axis=0, keepdims=True)
    Xc_tr = X_tr - x_mean
    Yc_tr = Y_tr - y_mean
    Xc_va = X_va - x_mean
    Yc_va = Y_va - y_mean

    XtX = Xc_tr.T @ Xc_tr
    XtY = Xc_tr.T @ Yc_tr
    eye = np.eye(D, dtype=np.float64)

    va_tot = float(np.sum((Y_va - Y_va.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
    best_alpha = alphas[0]
    best_W = None
    best_mse = float("inf")
    best_val_r2 = -float("inf")

    for alpha in alphas:
        W = np.linalg.solve(XtX + alpha * eye, XtY)  # (D, D)
        pred_va = Xc_va @ W + y_mean
        mse_va = float(np.mean((Y_va - pred_va) ** 2))
        if mse_va < best_mse:
            best_mse = mse_va
            best_alpha = float(alpha)
            best_W = W
            best_val_r2 = float(1.0 - np.sum((Y_va - pred_va) ** 2) / va_tot)

    return {
        "W": best_W,
        "x_mean": x_mean,
        "y_mean": y_mean,
        "best_alpha": best_alpha,
        "val_r2": best_val_r2,
    }


def predict_ridge(ridge_model, Z_pred: np.ndarray) -> np.ndarray:
    orig_shape = Z_pred.shape
    D = orig_shape[-1]
    X = Z_pred.reshape(-1, D).astype(np.float64)
    out = (X - ridge_model["x_mean"]) @ ridge_model["W"] + ridge_model["y_mean"]
    return out.reshape(orig_shape).astype(np.float32)


def run_test4_bridge(
    encoder,
    device,
    Y_test: np.ndarray,
    Z_Y_test: np.ndarray,
    Z_pred_test: np.ndarray,
    Y_pred_test: np.ndarray,
    Y_recon_test: np.ndarray,
    Z_pred_train: np.ndarray,
    R_Z_train: np.ndarray,
    Z_pred_val: np.ndarray,
    R_Z_val: np.ndarray,
    n_jacobian_samples: int = 2000,
    svd_batch_size: int = 256,
):
    """Run all Test 4 Latent-to-Observation Bridge diagnostics."""
    N, H, D = Z_Y_test.shape
    C = Y_test.shape[-1]

    R_Z_test = Z_Y_test - Z_pred_test
    R_Y_test = Y_test - Y_pred_test

    # 1. AE Reconstruction Floor & Headroom
    ae_recon_mse = float(np.mean((Y_recon_test - Y_test) ** 2))
    ae_recon_mae = float(np.mean(np.abs(Y_recon_test - Y_test)))
    forecast_mse = float(np.mean((Y_pred_test - Y_test) ** 2))
    forecast_mae = float(np.mean(np.abs(Y_pred_test - Y_test)))
    latent_mse = float(np.mean(R_Z_test ** 2))
    latent_mae = float(np.mean(np.abs(R_Z_test)))

    z_p_flat = torch.from_numpy(Z_pred_test.reshape(-1, D))
    z_y_flat = torch.from_numpy(Z_Y_test.reshape(-1, D))
    latent_cos = float(F.cosine_similarity(z_p_flat, z_y_flat, dim=-1).mean().item())
    headroom_ratio = float(1.0 - ae_recon_mse / max(forecast_mse, 1e-12))

    # Helper for batched decode on GPU
    def _batched_decode(Z_np: np.ndarray) -> np.ndarray:
        flat = Z_np.reshape(-1, D)
        outs = []
        with torch.no_grad():
            for s in range(0, flat.shape[0], 8192):
                zb = torch.from_numpy(flat[s : s + 8192]).float().to(device)
                yb = encoder_decode(encoder, zb, "AE").cpu().numpy()
                outs.append(yb)
        return np.concatenate(outs, axis=0).reshape(N, H, C)

    # Oracle interpolation curve: D(Z_pred + eta * R_Z)
    oracle_interp = {}
    for eta in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
        y_eta = _batched_decode(Z_pred_test + eta * R_Z_test)
        oracle_interp[f"eta_{eta}"] = float(np.mean((y_eta - Y_test) ** 2))

    # 2. Latent scale & ReLU orthant profile
    zy_stds = np.std(Z_Y_test.reshape(-1, D), axis=0)
    dead_zy_mask = zy_stds < 1e-6
    active_stds = zy_stds[~dead_zy_mask]
    frac_zpred_neg = float(np.mean(Z_pred_test < 0.0))

    Z_pred_clamped = np.maximum(Z_pred_test, 0.0)
    latent_mse_clamped = float(np.mean((Z_Y_test - Z_pred_clamped) ** 2))
    Y_pred_clamped = _batched_decode(Z_pred_clamped)
    obs_mse_clamped = float(np.mean((Y_pred_clamped - Y_test) ** 2))

    # 3. Leak-free Ridge probe Z_pred -> R_Z for predictable component R_Z_hat
    ridge = fit_leakfree_latent_ridge(Z_pred_train, R_Z_train, Z_pred_val, R_Z_val)
    R_Z_hat_test = predict_ridge(ridge, Z_pred_test)
    test_rz_var = float(np.sum((R_Z_test - R_Z_test.mean(axis=(0, 1), keepdims=True)) ** 2)) + 1e-12
    ridge_test_latent_r2 = float(1.0 - np.sum((R_Z_test - R_Z_hat_test) ** 2) / test_rz_var)

    # Actual decoded observation MSE when stepping along Ridge-predicted R_Z_hat
    ridge_step_obs_mse = {}
    for eta in (0.0, 0.1, 0.25, 0.5, 1.0):
        y_step = _batched_decode(Z_pred_test + eta * R_Z_hat_test)
        ridge_step_obs_mse[f"eta_{eta}"] = float(np.mean((y_step - Y_test) ** 2))

    # 4. Exact Analytical Decoder Jacobian SVD & Subspace Projection
    W1, b1, W2, b2 = get_mlp_decoder_weights(encoder)
    total_pts = N * H
    stride = max(1, total_pts // n_jacobian_samples)
    idx_sub = np.arange(0, total_pts, stride)[:n_jacobian_samples]

    Z_p_sub = torch.from_numpy(Z_pred_test.reshape(-1, D)[idx_sub]).float().to(device)
    R_Z_sub = torch.from_numpy(R_Z_test.reshape(-1, D)[idx_sub]).float().to(device)
    R_Z_hat_sub = torch.from_numpy(R_Z_hat_test.reshape(-1, D)[idx_sub]).float().to(device)
    R_Y_sub = torch.from_numpy(R_Y_test.reshape(-1, C)[idx_sub]).float().to(device)

    jac_autograd_max_err = verify_jacobian_against_autograd(encoder, Z_p_sub)

    ranks = []
    eff_ranks = []
    sig_max_list = []
    sig_min_list = []
    cond_list = []
    margins_list = []

    tot_rz_row_e = 0.0
    tot_rz_e = 0.0
    per_step_rz_row_frac = []

    pred_rz_row_e = 0.0
    pred_rz_e = 0.0
    per_step_pred_rz_row_frac = []

    lat_align_sum = 0.0
    obs_jac_align_sum = 0.0
    obs_jac_norm2_sum = 0.0
    lin_err_01_list = []
    lin_err_10_list = []

    with torch.no_grad():
        for s in range(0, Z_p_sub.shape[0], svd_batch_size):
            zb = Z_p_sub[s : s + svd_batch_size]
            rzb = R_Z_sub[s : s + svd_batch_size]
            rzhb = R_Z_hat_sub[s : s + svd_batch_size]
            ryb = R_Y_sub[s : s + svd_batch_size]

            J, margins = analytical_decoder_jacobian(zb, W1, b1, W2)  # (B, C, D)
            margins_list.append(margins.cpu().numpy())

            # Local linearization fidelity at eta=0.1 and eta=1.0
            y0 = encoder_decode(encoder, zb, "AE")
            for eta, acc_list in ((0.1, lin_err_01_list), (1.0, lin_err_10_list)):
                y_true_step = encoder_decode(encoder, zb + eta * rzb, "AE")
                dy_true = y_true_step - y0
                dy_lin = torch.einsum("bcd,bd->bc", J, eta * rzb)
                rel = torch.linalg.norm(dy_true - dy_lin, dim=-1) / (
                    torch.linalg.norm(dy_true, dim=-1) + 1e-12
                )
                acc_list.append(rel.cpu().numpy())

            # Adjoint alignment: <r_Z, r_Z_hat> vs <J^T r_Y, r_Z_hat>
            lat_align_sum += float((rzb * rzhb).sum().item())
            J_rzh = torch.einsum("bcd,bd->bc", J, rzhb)
            obs_jac_align_sum += float((ryb * J_rzh).sum().item())
            obs_jac_norm2_sum += float((J_rzh ** 2).sum().item())

            # Thin SVD: J = U S Vh, S: (B, min(C, D)), Vh: (B, min(C, D), D)
            _, S, Vh = torch.linalg.svd(J, full_matrices=False)
            tol = S[:, :1] * max(C, D) * 1e-6
            active = S > tol
            r_b = active.sum(dim=-1)
            ranks.append(r_b.cpu().numpy())

            # Effective rank = exp(H(S / sum(S)))
            p_s = (S * active.to(S.dtype)) / (S * active.to(S.dtype)).sum(dim=-1, keepdim=True).clamp_min(1e-12)
            ent = -(p_s * (p_s.clamp_min(1e-12)).log()).sum(dim=-1)
            eff_ranks.append(torch.exp(ent).cpu().numpy())

            s_max = S[:, 0]
            # Minimum active singular value per sample
            s_min_masked = torch.where(active, S, torch.full_like(S, float("inf")))
            s_min = s_min_masked.min(dim=-1).values
            valid_cond = torch.isfinite(s_min) & (s_min > 1e-12)
            cond = torch.where(valid_cond, s_max / s_min.clamp_min(1e-12), torch.full_like(s_max, float("nan")))

            sig_max_list.append(s_max.cpu().numpy())
            sig_min_list.append(torch.where(valid_cond, s_min, torch.zeros_like(s_min)).cpu().numpy())
            cond_list.append(cond.cpu().numpy())

            # Orthonormal projection onto row(J): Vh_active^T (Vh_active r)
            active_f = active.to(S.dtype)

            coeffs_tot = torch.einsum("bkd,bd->bk", Vh, rzb) * active_f
            e_row_tot = (coeffs_tot ** 2).sum(dim=-1)
            e_tot = (rzb ** 2).sum(dim=-1)
            tot_rz_row_e += float(e_row_tot.sum().item())
            tot_rz_e += float(e_tot.sum().item())
            per_step_rz_row_frac.append((e_row_tot / e_tot.clamp_min(1e-12)).cpu().numpy())

            coeffs_pred = torch.einsum("bkd,bd->bk", Vh, rzhb) * active_f
            e_row_pred = (coeffs_pred ** 2).sum(dim=-1)
            e_pred = (rzhb ** 2).sum(dim=-1)
            pred_rz_row_e += float(e_row_pred.sum().item())
            pred_rz_e += float(e_pred.sum().item())
            per_step_pred_rz_row_frac.append((e_row_pred / e_pred.clamp_min(1e-12)).cpu().numpy())

    ranks_arr = np.concatenate(ranks)
    eff_ranks_arr = np.concatenate(eff_ranks)
    sig_max_arr = np.concatenate(sig_max_list)
    sig_min_arr = np.concatenate(sig_min_list)
    cond_arr = np.concatenate(cond_list)
    cond_valid = cond_arr[np.isfinite(cond_arr)]
    margins_arr = np.concatenate(margins_list)
    per_step_rz_arr = np.concatenate(per_step_rz_row_frac)
    per_step_pred_arr = np.concatenate(per_step_pred_rz_row_frac)
    lin_err_01_arr = np.concatenate(lin_err_01_list)
    lin_err_10_arr = np.concatenate(lin_err_10_list)

    n_sub = int(Z_p_sub.shape[0])
    total_rz_row_frac = float(tot_rz_row_e / max(tot_rz_e, 1e-12))
    pred_rz_row_frac = float(pred_rz_row_e / max(pred_rz_e, 1e-12))
    iso_baseline = float(min(C, D) / D)

    return {
        "dims": {"C": int(C), "D": int(D), "regime": "expansion" if D > C else ("compression" if D < C else "equal")},
        "ae_floor_and_headroom": {
            "ae_recon_mse": ae_recon_mse,
            "ae_recon_mae": ae_recon_mae,
            "forecast_mse": forecast_mse,
            "forecast_mae": forecast_mae,
            "latent_mse": latent_mse,
            "latent_mae": latent_mae,
            "latent_cos": latent_cos,
            "headroom_ratio": headroom_ratio,
            "oracle_interpolation_obs_mse": oracle_interp,
        },
        "latent_scale_and_relu_orthant": {
            "n_dead_zy_channels": int(dead_zy_mask.sum()),
            "frac_dead_zy_channels": float(dead_zy_mask.mean()),
            "active_zy_std_min": float(active_stds.min()) if len(active_stds) else 0.0,
            "active_zy_std_median": float(np.median(active_stds)) if len(active_stds) else 0.0,
            "active_zy_std_max": float(active_stds.max()) if len(active_stds) else 0.0,
            "frac_zpred_negative": frac_zpred_neg,
            "latent_mse_before_relu_clamp": latent_mse,
            "latent_mse_after_relu_clamp": latent_mse_clamped,
            "obs_mse_before_relu_clamp": forecast_mse,
            "obs_mse_after_relu_clamp": obs_mse_clamped,
        },
        "jacobian_geometry": {
            "n_samples_evaluated": n_sub,
            "autograd_max_abs_diff": jac_autograd_max_err,
            "rank_mean": float(ranks_arr.mean()),
            "rank_min": int(ranks_arr.min()),
            "effective_rank_mean": float(eff_ranks_arr.mean()),
            "sigma_max_median": float(np.median(sig_max_arr)),
            "sigma_min_median": float(np.median(sig_min_arr)),
            "cond_median": float(np.median(cond_valid)) if len(cond_valid) else None,
            "cond_p90": float(np.percentile(cond_valid, 90)) if len(cond_valid) else None,
            "cond_mean": float(np.mean(cond_valid)) if len(cond_valid) else None,
            "relu_margin_median": float(np.median(margins_arr)),
            "relu_margin_p10": float(np.percentile(margins_arr, 10)),
            "frac_margin_gt_0.01_sqrtD": float(np.mean(margins_arr > 0.01 * np.sqrt(D))),
            "frac_margin_gt_0.05_sqrtD": float(np.mean(margins_arr > 0.05 * np.sqrt(D))),
            "frac_margin_gt_0.10_sqrtD": float(np.mean(margins_arr > 0.10 * np.sqrt(D))),
            "local_linearization_rel_err_eta0.1_median": float(np.median(lin_err_01_arr)),
            "local_linearization_rel_err_eta1.0_median": float(np.median(lin_err_10_arr)),
        },
        "subspace_projection": {
            "isotropic_row_baseline": iso_baseline,
            "total_RZ_row_energy_frac": total_rz_row_frac,
            "total_RZ_null_energy_frac": float(1.0 - total_rz_row_frac),
            "total_RZ_row_frac_per_step_median": float(np.median(per_step_rz_arr)),
            "total_RZ_enrichment_vs_isotropic": float(total_rz_row_frac / max(iso_baseline, 1e-12)),
            "ridge_probe_alpha": ridge["best_alpha"],
            "ridge_probe_val_latent_r2": ridge["val_r2"],
            "ridge_probe_test_latent_r2": ridge_test_latent_r2,
            "pred_RZ_hat_row_energy_frac": pred_rz_row_frac,
            "pred_RZ_hat_null_energy_frac": float(1.0 - pred_rz_row_frac),
            "pred_RZ_hat_row_frac_per_step_median": float(np.median(per_step_pred_arr)),
            "pred_RZ_hat_enrichment_vs_isotropic": float(pred_rz_row_frac / max(iso_baseline, 1e-12)),
            "adjoint_check": {
                "mean_latent_alignment_rZ_rZhat": float(lat_align_sum / n_sub),
                "mean_obs_jacobian_alignment_JTrY_rZhat": float(obs_jac_align_sum / n_sub),
                "local_optimal_step_delta_star_obs": float(
                    obs_jac_align_sum / max(obs_jac_norm2_sum, 1e-12)
                ),
                "decoded_obs_mse_along_ridge_rZhat": ridge_step_obs_mse,
            },
        },
    }


# ---------------------------------------------------------------------------
# Extraction & CLI Entry Point
# ---------------------------------------------------------------------------

def extract_split_tensors(args, model, encoder, loader, device, latent_norm=None):
    """Collect (Y, Z_Y, Z_pred, Y_pred, Y_recon) in chronological order (no shuffle)."""
    model.eval()
    encoder.eval()
    ys, z_ys, z_preds, y_preds, y_recons = [], [], [], [], []
    with torch.no_grad():
        for batch_x, batch_y, batch_x_mark, batch_y_mark in loader:
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_x_mark = batch_x_mark.float().to(device)
            batch_y_mark = batch_y_mark.float().to(device)
            y_target = batch_y[:, -args.pred_len :, :]

            z_x = encoder_encode(encoder, batch_x, "AE", latent_norm)
            z_y = encoder_encode(encoder, y_target, "AE", None)
            dec_inp = build_dec_inp_latent(z_x, args.label_len, args.pred_len, args.d_model, device)
            z_pred = model(z_x, batch_x_mark, dec_inp, batch_y_mark)[:, -args.pred_len :, :]

            y_pred = encoder_decode(encoder, z_pred, "AE")
            y_recon = encoder_decode(encoder, z_y, "AE")

            ys.append(y_target.cpu().numpy())
            z_ys.append(z_y.cpu().numpy())
            z_preds.append(z_pred.cpu().numpy())
            y_preds.append(y_pred.cpu().numpy())
            y_recons.append(y_recon.cpu().numpy())

    return (
        np.concatenate(ys, axis=0),
        np.concatenate(z_ys, axis=0),
        np.concatenate(z_preds, axis=0),
        np.concatenate(y_preds, axis=0),
        np.concatenate(y_recons, axis=0),
    )


def parse_args():
    p = argparse.ArgumentParser(description="LatentTSF Residual Diagnostics (Tests 1 and 4)")
    p.add_argument("--task_name", type=str, default="long_term_forecast")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--root_path", type=str, required=True)
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--features", type=str, default="M")
    p.add_argument("--target", type=str, default="OT")
    p.add_argument("--freq", type=str, default="h")
    p.add_argument("--embed", type=str, default="timeF")
    p.add_argument("--seasonal_patterns", type=str, default="Monthly")

    p.add_argument("--seq_len", type=int, default=720)
    p.add_argument("--label_len", type=int, default=0)
    p.add_argument("--pred_len", type=int, default=96)
    p.add_argument("--step", type=int, default=1, help="Train/val stride (test always forced to step=1)")

    p.add_argument("--enc_in", type=int, required=True)
    p.add_argument("--dec_in", type=int, required=True)
    p.add_argument("--c_out", type=int, required=True)
    p.add_argument("--d_model", type=int, required=True)
    p.add_argument("--d_ff", type=int, required=True)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--e_layers", type=int, default=2)
    p.add_argument("--d_layers", type=int, default=1)
    p.add_argument("--moving_avg", type=int, default=25)
    p.add_argument("--factor", type=int, default=1)
    p.add_argument("--distil", action="store_false", default=True)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--activation", type=str, default="gelu")
    p.add_argument("--use_norm", type=int, default=1)
    p.add_argument("--individual", action="store_true", default=False)
    p.add_argument("--augmentation_ratio", type=int, default=0)

    p.add_argument("--ae_type", type=str, default="MLP")
    p.add_argument("--autoencoder_path", type=str, required=True)
    p.add_argument("--forecaster_path", type=str, required=True)
    p.add_argument("--use_latent_norm", action="store_true", default=False)

    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use_gpu", type=bool, default=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--gpu_type", type=str, default="cuda")
    p.add_argument("--use_multi_gpu", action="store_true", default=False)
    p.add_argument("--devices", type=str, default="0")

    p.add_argument("--n_jacobian_samples", type=int, default=2000)
    p.add_argument("--output_json", type=str, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = acquire_device(args)

    # Load frozen AE
    encoder = get_autoencoder(args).float().to(device)
    encoder.load_state_dict(torch.load(args.autoencoder_path, map_location=device))
    for p in encoder.parameters():
        p.requires_grad = False
    encoder.eval()

    # Load frozen Stage-2 latent forecaster
    orig_dims = (args.enc_in, args.dec_in, args.c_out)
    args.enc_in = args.dec_in = args.c_out = args.d_model
    model = model_dict[args.model].Model(args).float().to(device)
    args.enc_in, args.dec_in, args.c_out = orig_dims
    model.load_state_dict(torch.load(args.forecaster_path, map_location=device))
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    latent_norm = nn.LayerNorm(args.d_model, elementwise_affine=False).to(device) if args.use_latent_norm else None

    # Train/val loaders (non-shuffled for deterministic extraction; use args.step)
    train_set, _ = get_data(args, flag="train")
    val_set, _ = get_data(args, flag="val")
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, drop_last=False
    )
    val_loader = torch.utils.data.DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, drop_last=False
    )

    # Force step=1 on test set so h=1 errors and non-overlapping blocks are chronologically exact
    test_args = copy.deepcopy(args)
    test_args.step = 1
    _, test_loader = get_data(test_args, flag="test")

    print("Extracting train/val/test residuals...", flush=True)
    _, Z_Y_tr, Z_pred_tr, _, _ = extract_split_tensors(args, model, encoder, train_loader, device, latent_norm)
    _, Z_Y_va, Z_pred_va, _, _ = extract_split_tensors(args, model, encoder, val_loader, device, latent_norm)
    Y_te, Z_Y_te, Z_pred_te, Y_pred_te, Y_recon_te = extract_split_tensors(
        test_args, model, encoder, test_loader, device, latent_norm
    )

    R_Z_tr = Z_Y_tr - Z_pred_tr
    R_Z_va = Z_Y_va - Z_pred_va
    R_Z_te = Z_Y_te - Z_pred_te
    R_Y_te = Y_te - Y_pred_te

    print("Running Test 1 (Autocorrelation / Ljung-Box)...", flush=True)
    t1 = run_test1_autocorrelation(R_Z_te, R_Y_te, pred_len=args.pred_len, seed=args.seed)

    print("Running Test 4 (Latent-to-Observation Bridge & Decoder Jacobian)...", flush=True)
    t4 = run_test4_bridge(
        encoder=encoder,
        device=device,
        Y_test=Y_te,
        Z_Y_test=Z_Y_te,
        Z_pred_test=Z_pred_te,
        Y_pred_test=Y_pred_te,
        Y_recon_test=Y_recon_te,
        Z_pred_train=Z_pred_tr,
        R_Z_train=R_Z_tr,
        Z_pred_val=Z_pred_va,
        R_Z_val=R_Z_va,
        n_jacobian_samples=args.n_jacobian_samples,
    )

    report = {
        "config": {
            "dataset": args.data_path.split(".")[0],
            "model": args.model,
            "seq_len": args.seq_len,
            "pred_len": args.pred_len,
            "enc_in": args.enc_in,
            "d_model": args.d_model,
            "d_ff": args.d_ff,
            "train_step": args.step,
            "test_step": 1,
            "autoencoder_path": args.autoencoder_path,
            "forecaster_path": args.forecaster_path,
        },
        "test1_autocorrelation": t1,
        "test4_latent_obs_bridge": t4,
    }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Saved diagnostic report to {out_path}", flush=True)

    # Concise console summary
    rz_h1 = t1["latent_RZ"]["h1_errors"]
    ry_h1 = t1["obs_RY"]["h1_errors"]
    af = t4["ae_floor_and_headroom"]
    jg = t4["jacobian_geometry"]
    sp = t4["subspace_projection"]
    print(
        f"\n[SUMMARY] {report['config']['dataset']} | {args.model} | pl={args.pred_len} (C={args.enc_in}, D={args.d_model})\n"
        f"  Test 1 (h=1, lag24 p<1e-6): R_Z={rz_h1['ljung_box']['lag_24']['frac_p_lt_1e-6']*100:.1f}% "
        f"(|ACF1|={rz_h1['acf_lag_1']['mean_abs']:.3f}, dead={rz_h1['n_dead_channels']}/{rz_h1['n_channels']}) | "
        f"R_Y={ry_h1['ljung_box']['lag_24']['frac_p_lt_1e-6']*100:.1f}% (|ACF1|={ry_h1['acf_lag_1']['mean_abs']:.3f})\n"
        f"  Test 4 (Floor): Forecast MSE={af['forecast_mse']:.4f}, AE Floor={af['ae_recon_mse']:.4f} "
        f"(Headroom={af['headroom_ratio']*100:.1f}%)\n"
        f"  Test 4 (Jacobian): kappa_med={jg['cond_median']:.2f}, eff_rank={jg['effective_rank_mean']:.2f}/{min(args.enc_in, args.d_model)}, "
        f"lin_err(0.1)={jg['local_linearization_rel_err_eta0.1_median']:.3f}\n"
        f"  Test 4 (Subspace): row_frac(R_Z)={sp['total_RZ_row_energy_frac']*100:.1f}%, "
        f"row_frac(R_Z_hat)={sp['pred_RZ_hat_row_energy_frac']*100:.1f}% "
        f"(iso={sp['isotropic_row_baseline']*100:.1f}%), Ridge test R2={sp['ridge_probe_test_latent_r2']:.4f}\n"
        f"  Test 4 (Ridge Step Obs MSE): base={sp['adjoint_check']['decoded_obs_mse_along_ridge_rZhat']['eta_0.0']:.4f} "
        f"-> eta0.25={sp['adjoint_check']['decoded_obs_mse_along_ridge_rZhat']['eta_0.25']:.4f}, "
        f"eta1.0={sp['adjoint_check']['decoded_obs_mse_along_ridge_rZhat']['eta_1.0']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
