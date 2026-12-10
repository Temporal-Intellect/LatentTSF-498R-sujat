"""
Part 2: Controlled Single-Variable Representation-Learning Pipeline Ablation (P0 -> P6).

Runs Stage-1 AE pretraining (for P4, P5, P6) + AE geometric/OOD diagnostics +
apples-to-apples Stage-2 forecasting across 8 controlled variants:
  1. P0_RawObs:          Direct observation TSF (MSE)
  2. P0_RawObs_RevIN:    Direct observation TSF + Causal Window-Anchored RevIN
  3. P1_Official_Latent: Shipped ReLU-MAE AE + Official Stage-2 (10*MSE + 15*Cos)
  4. P2_NoCosBias:       Shipped ReLU-MAE AE + Pure Euclidean Latent MSE (beta=0)
  5. P3_JacMetric:       Shipped ReLU-MAE AE + Detached Jacobian-Metric Loss
  6. P4_IsoFullAE:       Full-Space Isometric AE (no final ReLU, VICReg + J_D isometry) + JacMetric
  7. P5_EquivStateAE:    Causal Window-Anchored Equivariance + IsoFullAE + JacMetric
  8. P6_KoopmanCausalAE: Causal Delay-Lifting + Koopman Prior + Window-Anchored Equivariance + JacMetric
"""

import argparse
import copy
import gc
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from my_AE import AutoEncoder
from my_train import build_dec_inp_latent, build_dec_inp_original, cosine_similarity_loss
from my_utils import acquire_device, get_data, model_dict, set_seed
from rep_learning_audit import compute_effective_rank, extract_continuous_splits
from rep_pipeline_models import (
    CausalKoopmanAutoEncoder,
    IsoFullAutoEncoder,
    assert_strict_causality,
    compute_window_anchor,
    differentiable_decoder_iso_penalty,
    gelu_derivative,
    mlp_decoder_jvp,
    verify_gelu_jvp_against_autograd,
    vicreg_latent_regularizer,
)
from utils.metrics import metric
from utils.tools import adjust_learning_rate


def make_exp_args(cfg: dict, model_name: str, pred_len: int, train_epochs: int = 50, gpu_type: str = "cuda"):
    return argparse.Namespace(
        task_name="long_term_forecast",
        is_training=1,
        model_id=f"RepAbl_{model_name}_{cfg['hf_name']}_pl{pred_len}",
        model=model_name,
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
        pred_len=pred_len,
        step=cfg["step"],
        enc_in=cfg["enc_in"],
        dec_in=cfg["enc_in"],
        c_out=cfg["enc_in"],
        d_model=cfg["d_model"],
        d_ff=cfg["d_ff"],
        n_heads=4,
        e_layers=2,
        d_layers=1,
        moving_avg=25,
        factor=1,
        distil=True,
        dropout=0.1,
        activation="gelu",
        channel_independence=1,
        decomp_method="moving_avg",
        use_norm=1,
        down_sampling_layers=0,
        down_sampling_window=1,
        down_sampling_method=None,
        seg_len=96,
        individual=False,
        augmentation_ratio=0,
        expand=2,
        d_conv=4,
        top_k=5,
        num_kernels=6,
        patch_len=16,
        alpha=0.1,
        top_p=0.5,
        pos=1,
        batch_size=cfg["batch_size"],
        accum_steps=cfg["accum_steps"],
        learning_rate=cfg["lr"],
        train_epochs=train_epochs,
        patience=5,
        lradj="cosine",
        use_lradj=1,
        num_workers=2,
        seed=42,
        use_gpu=True,
        gpu=0,
        gpu_type=gpu_type,
        use_multi_gpu=False,
        devices="0",
    )


# ---------------------------------------------------------------------------
# Stage 1 Trainers for P4 (IsoFull), P5 (EquivIso), P6 (KoopmanCausal)
# ---------------------------------------------------------------------------

def train_p4_isofull_ae(X_tr: np.ndarray, X_va: np.ndarray, cfg: dict, device, seed: int = 42) -> IsoFullAutoEncoder:
    """Train global-coordinate IsoFullAutoEncoder on continuous train timestamps."""
    set_seed(seed)
    C, D, d_ff = cfg["enc_in"], cfg["d_model"], cfg["d_ff"]
    ae = IsoFullAutoEncoder(C, D, d_ff).float().to(device)
    verify_gelu_jvp_against_autograd(ae.decoder, D, device)

    bs = 256 if C > 300 else 512
    lr = 5e-4 if C > 300 else 1e-3
    epochs = 160 if C > 300 else 200
    patience = 25
    warmup = 15

    tr_ds = TensorDataset(torch.from_numpy(X_tr))
    tr_loader = DataLoader(tr_ds, batch_size=bs, shuffle=True, drop_last=False)
    X_va_t = torch.from_numpy(X_va).float().to(device)

    opt = torch.optim.AdamW(ae.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_val = float("inf")
    best_state = None
    wait = 0

    for ep in range(epochs):
        ae.train()
        for (xb,) in tr_loader:
            xb = xb.float().to(device)
            opt.zero_grad(set_to_none=True)
            zb = ae.encode(xb)
            xh = ae.decode(zb)
            loss_rec = 0.5 * F.mse_loss(xh, xb) + 0.5 * F.l1_loss(xh, xb)
            loss_vic = vicreg_latent_regularizer(zb)
            loss_iso = differentiable_decoder_iso_penalty(ae.decoder, zb)
            loss = loss_rec + 0.05 * loss_vic + 0.05 * loss_iso
            loss.backward()
            opt.step()
        sched.step()

        ae.eval()
        with torch.no_grad():
            val_losses = []
            for s in range(0, X_va_t.shape[0], 4096):
                xvb = X_va_t[s : s + 4096]
                xhv = ae(xvb)
                v_rec = 0.5 * F.mse_loss(xhv, xvb) + 0.5 * F.l1_loss(xhv, xvb)
                val_losses.append(float(v_rec.item()) * xvb.shape[0])
            val_rec = sum(val_losses) / max(1, X_va_t.shape[0])

        if ep >= warmup:
            if val_rec < best_val - 1e-6:
                best_val = val_rec
                best_state = copy.deepcopy(ae.state_dict())
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

    if best_state is not None:
        ae.load_state_dict(best_state)
    for p in ae.parameters():
        p.requires_grad = False
    ae.eval()
    return ae


def _build_anchored_windows(series_2d: np.ndarray, seq_len: int, horizon: int, stride: int) -> np.ndarray:
    """Slice sliding windows of length (seq_len + horizon) from continuous 2D array."""
    win_len = seq_len + horizon
    total = series_2d.shape[0]
    if total < win_len:
        raise ValueError(f"Series length {total} < window length {win_len}")
    starts = list(range(0, total - win_len + 1, stride))
    windows = np.stack([series_2d[s : s + win_len] for s in starts], axis=0)
    return windows.astype(np.float32)


def train_window_anchored_ae(
    X_tr: np.ndarray,
    X_va_full: np.ndarray,
    cfg: dict,
    device,
    causal_koopman: bool,
    seq_len: int = 720,
    horizon_ref: int = 96,
    seed: int = 42,
):
    """
    Train P5 (Window-Anchored IsoFullAutoEncoder) or P6 (Window-Anchored CausalKoopmanAutoEncoder).
    X_va_full includes the `seq_len` lookback context before val split so full 816-step windows exist.
    """
    set_seed(seed)
    C, D, d_ff = cfg["enc_in"], cfg["d_model"], cfg["d_ff"]
    if causal_koopman:
        ae = CausalKoopmanAutoEncoder(C, D, d_ff).float().to(device)
        assert_strict_causality(ae, device)
    else:
        ae = IsoFullAutoEncoder(C, D, d_ff).float().to(device)
    verify_gelu_jvp_against_autograd(ae.decoder, D, device)

    # Choose stride so ~400-1000 windows cover every datapoint ~25-50x while keeping RAM/time compact
    n_avail = max(1, X_tr.shape[0] - (seq_len + horizon_ref))
    target_wins = 360 if C > 300 else 800
    stride_tr = max(4, n_avail // target_wins)
    stride_va = max(8, max(1, X_va_full.shape[0] - (seq_len + horizon_ref)) // 200)

    W_tr = _build_anchored_windows(X_tr, seq_len, horizon_ref, stride_tr)
    W_va = _build_anchored_windows(X_va_full, seq_len, horizon_ref, stride_va)

    # Pre-normalize each window strictly by its own first `seq_len` causal statistics
    def _anchor_np(W: np.ndarray) -> np.ndarray:
        x_part = W[:, :seq_len, :]
        mu = x_part.mean(axis=1, keepdims=True)
        std = np.sqrt(x_part.var(axis=1, keepdims=True) + 1e-5)
        return ((W - mu) / std).astype(np.float32)

    Wn_tr = _anchor_np(W_tr)
    Wn_va = _anchor_np(W_va)
    del W_tr, W_va

    bs = 16 if C > 300 else 32
    lr = 5e-4 if C > 300 else 1e-3
    epochs = 90 if C > 300 else 120
    patience = 15
    warmup = 12

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(Wn_tr)), batch_size=bs, shuffle=True, drop_last=False)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(Wn_va)), batch_size=bs, shuffle=False, drop_last=False)

    opt = torch.optim.AdamW(ae.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_val = float("inf")
    best_state = None
    wait = 0

    for ep in range(epochs):
        ae.train()
        for (wb,) in tr_loader:
            wb = wb.float().to(device)  # (B, L+H, C)
            opt.zero_grad(set_to_none=True)
            zb = ae.encode_seq(wb)      # (B, L+H, D)
            wh = ae.decode(zb)
            z_flat = zb.reshape(-1, D)
            loss_rec = 0.5 * F.mse_loss(wh, wb) + 0.5 * F.l1_loss(wh, wb)
            loss_vic = vicreg_latent_regularizer(z_flat)
            loss_iso = differentiable_decoder_iso_penalty(ae.decoder, z_flat)
            loss = loss_rec + 0.05 * loss_vic + 0.05 * loss_iso
            if causal_koopman:
                loss = loss + 0.05 * ae.koopman_loss(zb)
            loss.backward()
            opt.step()
        sched.step()

        ae.eval()
        val_sum = 0.0
        val_cnt = 0
        with torch.no_grad():
            for (wvb,) in va_loader:
                wvb = wvb.float().to(device)
                whv = ae(wvb)
                v_rec = 0.5 * F.mse_loss(whv, wvb) + 0.5 * F.l1_loss(whv, wvb)
                val_sum += float(v_rec.item()) * wvb.shape[0]
                val_cnt += wvb.shape[0]
        val_rec = val_sum / max(1, val_cnt)

        if ep >= warmup:
            if val_rec < best_val - 1e-6:
                best_val = val_rec
                best_state = copy.deepcopy(ae.state_dict())
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

    if best_state is not None:
        ae.load_state_dict(best_state)
    for p in ae.parameters():
        p.requires_grad = False
    ae.eval()
    return ae


@torch.no_grad()
def evaluate_ae_snapshot(ae: nn.Module, test_loader, pred_len: int, window_anchored: bool, device) -> dict:
    """
    Measure AE target reconstruction floor (in identical global test units!),
    dead channel fraction, centered/uncentered TTC, and median decoder kappa(J_D).
    """
    ae.eval()
    sq_err = 0.0
    abs_err = 0.0
    n_elem = 0
    z_samples = []
    ttc_unc_list = []
    ttc_cen_list = []

    for batch_x, batch_y, _, _ in test_loader:
        bx = batch_x.float().to(device)
        by = batch_y[:, -pred_len:, :].float().to(device)
        if window_anchored:
            mu, std = compute_window_anchor(bx)
            xn = (bx - mu) / std
            yn = (by - mu) / std
            if getattr(ae, "is_causal_seq", False):
                zy = ae.encode_seq(torch.cat([xn, yn], dim=1))[:, -pred_len:, :]
            else:
                zy = ae.encode(yn)
            yh = ae.decode(zy) * std + mu
        else:
            zy = ae.encode(by)
            yh = ae.decode(zy)

        diff = yh - by
        sq_err += float((diff * diff).sum().item())
        abs_err += float(diff.abs().sum().item())
        n_elem += diff.numel()

        ttc_unc_list.append(float(F.cosine_similarity(zy[:, :-1, :], zy[:, 1:, :], dim=-1).mean().item()))
        zyc = zy - zy.mean(dim=(0, 1), keepdim=True)
        ttc_cen_list.append(float(F.cosine_similarity(zyc[:, :-1, :], zyc[:, 1:, :], dim=-1).mean().item()))

        if sum(s.shape[0] for s in z_samples) < 512:
            flat_z = zy.reshape(-1, zy.shape[-1])
            step_s = max(1, flat_z.shape[0] // 64)
            z_samples.append(flat_z[::step_s][:64].detach().cpu())

    Z_cat = torch.cat(z_samples, dim=0)[:256].to(device)
    stds = Z_cat.std(dim=0).cpu().numpy()
    dead_frac = float(np.mean(stds < 1e-6))

    # Exact Jacobian SVD condition number on Z_cat
    fc1, act, fc2 = ae.decoder[0], ae.decoder[1], ae.decoder[2]
    s = F.linear(Z_cat, fc1.weight, fc1.bias)
    if isinstance(act, nn.ReLU):
        gp = (s > 0).to(Z_cat.dtype)
    else:
        gp = gelu_derivative(s)
    J = torch.einsum("cf,mf,fd->mcd", fc2.weight, gp, fc1.weight)
    _, S, _ = torch.linalg.svd(J, full_matrices=False)
    tol = S[:, :1] * max(J.shape[1], J.shape[2]) * 1e-6
    active = S > tol
    s_min = torch.where(active, S, torch.full_like(S, float("inf"))).min(dim=-1).values
    valid = torch.isfinite(s_min) & (s_min > 1e-12)
    conds = (S[valid, 0] / s_min[valid]).cpu().numpy()
    eff_rank = compute_effective_rank(Z_cat.cpu().numpy(), center=True)

    return {
        "test_target_recon_mse": float(sq_err / max(1, n_elem)),
        "test_target_recon_mae": float(abs_err / max(1, n_elem)),
        "dead_channel_frac": dead_frac,
        "ttc_uncentered": float(np.mean(ttc_unc_list)),
        "ttc_centered": float(np.mean(ttc_cen_list)),
        "erank_centered": eff_rank,
        "jacobian_cond_median": float(np.median(conds)) if len(conds) else None,
        "jacobian_rank_mean": float(active.sum(dim=-1).float().mean().item()),
    }


# ---------------------------------------------------------------------------
# Unified Stage-2 Forecaster Trainer & Evaluator for Variants P0 -> P6
# ---------------------------------------------------------------------------

def build_forecaster(args, is_latent: bool, device) -> nn.Module:
    orig = (args.enc_in, args.dec_in, args.c_out)
    if is_latent:
        args.enc_in = args.dec_in = args.c_out = args.d_model
    model = model_dict[args.model].Model(args).float().to(device)
    args.enc_in, args.dec_in, args.c_out = orig
    return model


def forward_variant_batch(
    variant: str,
    args,
    model: nn.Module,
    ae: nn.Module | None,
    batch_x: torch.Tensor,
    batch_y: torch.Tensor,
    batch_x_mark: torch.Tensor,
    batch_y_mark: torch.Tensor,
    device,
    is_train: bool,
):
    """
    Execute forward pass for any variant P0..P6.
    At eval time (is_train=False), `batch_y` is NEVER used to form inputs or statistics!
    Returns (loss, y_pred_obs, y_target_obs).
    """
    y_target = batch_y[:, -args.pred_len :, :]

    if variant == "P0_RawObs":
        dec_inp = build_dec_inp_original(batch_y, args.label_len, args.pred_len, device)
        y_pred = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[:, -args.pred_len :, :]
        loss = F.mse_loss(y_pred, y_target) if is_train else F.mse_loss(y_pred, y_target)
        return loss, y_pred, y_target

    if variant == "P0_RawObs_RevIN":
        mu, std = compute_window_anchor(batch_x)
        x_norm = (batch_x - mu) / std
        dec_inp = torch.zeros(batch_x.size(0), args.pred_len, args.enc_in, device=device, dtype=batch_x.dtype)
        y_norm_pred = model(x_norm, batch_x_mark, dec_inp, batch_y_mark)[:, -args.pred_len :, :]
        y_pred = y_norm_pred * std + mu
        loss = F.mse_loss(y_pred, y_target)
        return loss, y_pred, y_target

    # Latent variants P1..P6
    assert ae is not None
    window_anchored = variant in ("P5_EquivStateAE", "P6_KoopmanCausalAE")
    causal_seq = variant == "P6_KoopmanCausalAE"

    if window_anchored:
        mu, std = compute_window_anchor(batch_x)
        x_in = (batch_x - mu) / std
    else:
        mu, std = None, None
        x_in = batch_x

    # Strictly causal input encoding (uses ONLY batch_x!)
    z_x = ae.encode_seq(x_in) if causal_seq else ae.encode(x_in)
    dec_inp = build_dec_inp_latent(z_x, args.label_len, args.pred_len, args.d_model, device)
    z_pred = model(z_x, batch_x_mark, dec_inp, batch_y_mark)[:, -args.pred_len :, :]

    # Decode to observation space for validation/test (and exact monitoring)
    y_dec = ae.decode(z_pred)
    y_pred = (y_dec * std + mu) if window_anchored else y_dec

    if not is_train:
        return F.mse_loss(y_pred, y_target), y_pred, y_target

    # Training-only target encoding Z_Y
    with torch.no_grad():
        if window_anchored:
            y_in = (y_target - mu) / std
            if causal_seq:
                z_y = ae.encode_seq(torch.cat([x_in, y_in], dim=1))[:, -args.pred_len :, :]
            else:
                z_y = ae.encode(y_in)
        else:
            z_y = ae.encode(y_target)

    if variant == "P1_Official_Latent":
        loss = 10.0 * F.mse_loss(z_pred, z_y) + 15.0 * cosine_similarity_loss(z_pred, z_y)
    elif variant == "P2_NoCosBias":
        loss = 10.0 * F.mse_loss(z_pred, z_y)
    elif variant in ("P3_JacMetric", "P4_IsoFullAE", "P5_EquivStateAE", "P6_KoopmanCausalAE"):
        dz = z_y - z_pred
        jvp = mlp_decoder_jvp(ae.decoder, z_y, dz)  # (B, H, C)
        if window_anchored:
            jvp = jvp * std
        loss_jac = (jvp * jvp).mean()
        loss_iso_anchor = F.mse_loss(z_pred, z_y)
        loss = 10.0 * loss_jac + 0.05 * loss_iso_anchor
        if causal_seq:
            # First-difference velocity consistency in the exact Jacobian-projected metric
            ddz_t = (z_y[:, 1:, :] - z_y[:, :-1, :]) - (z_pred[:, 1:, :] - z_pred[:, :-1, :])
            jvp_vel = mlp_decoder_jvp(ae.decoder, z_y[:, 1:, :], ddz_t)
            if window_anchored:
                jvp_vel = jvp_vel * std
            loss = loss + 2.0 * (jvp_vel * jvp_vel).mean()
    else:
        raise ValueError(f"Unknown variant: {variant}")

    return loss, y_pred, y_target


def run_stage2_variant(
    variant: str,
    args,
    ae: nn.Module | None,
    train_loader,
    val_loader,
    test_loader,
    device,
) -> dict:
    """Train and evaluate a single Stage-2 variant with identical protocol to my_train.py."""
    t0 = time.time()
    set_seed(args.seed)
    is_latent = not variant.startswith("P0_")
    model = build_forecaster(args, is_latent=is_latent, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    best_val = float("inf")
    best_state = None
    wait = 0
    actual_epochs = 0
    train_steps = len(train_loader)
    accum_steps = args.accum_steps

    for epoch in range(args.train_epochs):
        actual_epochs = epoch + 1
        model.train()
        for i, (bx, by, bxm, bym) in enumerate(train_loader):
            if i % accum_steps == 0:
                opt.zero_grad(set_to_none=True)
            bx = bx.float().to(device)
            by = by.float().to(device)
            bxm = bxm.float().to(device)
            bym = bym.float().to(device)

            loss, _, _ = forward_variant_batch(
                variant, args, model, ae, bx, by, bxm, bym, device, is_train=True
            )
            win_sz = min(accum_steps, train_steps - (i // accum_steps) * accum_steps)
            (loss / win_sz).backward()
            if (i + 1) % accum_steps == 0:
                opt.step()
        if train_steps % accum_steps != 0:
            opt.step()

        # Validation on observation-space MSE (identical across ALL variants P0..P6)
        model.eval()
        val_losses = []
        with torch.no_grad():
            for bx, by, bxm, bym in val_loader:
                bx = bx.float().to(device)
                by = by.float().to(device)
                bxm = bxm.float().to(device)
                bym = bym.float().to(device)
                v_loss, _, _ = forward_variant_batch(
                    variant, args, model, ae, bx, by, bxm, bym, device, is_train=False
                )
                val_losses.append(float(v_loss.item()))
        val_mse = float(np.mean(val_losses))

        if val_mse < best_val:
            best_val = val_mse
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= args.patience:
                break

        if args.use_lradj:
            adjust_learning_rate(opt, epoch + 1, args)

    if best_state is not None:
        model.load_state_dict(best_state)

    # Final Test Evaluation
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for bx, by, bxm, bym in test_loader:
            bx = bx.float().to(device)
            by = by.float().to(device)
            bxm = bxm.float().to(device)
            bym = bym.float().to(device)
            _, y_pred, y_true = forward_variant_batch(
                variant, args, model, ae, bx, by, bxm, bym, device, is_train=False
            )
            preds.append(y_pred.cpu().numpy())
            trues.append(y_true.cpu().numpy())

    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)
    mae, mse, rmse, mape, mspe = metric(preds, trues)

    return {
        "variant": variant,
        "mse": float(mse),
        "mae": float(mae),
        "rmse": float(rmse),
        "val_mse": float(best_val),
        "actual_epochs": int(actual_epochs),
        "time_sec": round(time.time() - t0, 2),
    }


VARIANTS_ORDER = [
    "P0_RawObs",
    "P0_RawObs_RevIN",
    "P1_Official_Latent",
    "P2_NoCosBias",
    "P3_JacMetric",
    "P4_IsoFullAE",
    "P5_EquivStateAE",
    "P6_KoopmanCausalAE",
]


def run_dataset_ablation_suite(
    ds_key: str,
    cfg: dict,
    tasks: list[tuple[str, int]],
    stage2_epochs: int = 50,
    gpu_type: str = "cuda",
) -> dict:
    """
    Train P4, P5, P6 AutoEncoders ONCE for `ds_key`, snapshot all 4 AEs, and
    evaluate all 8 variants across every (model_name, pred_len) task for `ds_key`.
    """
    print(f"\n==================== DATASET SUITE: {ds_key} (C={cfg['enc_in']} -> D={cfg['d_model']}) ====================", flush=True)
    base_args = make_exp_args(cfg, model_name="DLinear", pred_len=96, train_epochs=stage2_epochs, gpu_type=gpu_type)
    device = acquire_device(base_args)

    # Load official AE
    ae_official = AutoEncoder(base_args).float().to(device)
    ae_official.load_state_dict(torch.load(cfg["ae_path"], map_location=device))
    for p in ae_official.parameters():
        p.requires_grad = False
    ae_official.eval()

    # Continuous splits for Stage-1 training
    tr_set, _ = get_data(base_args, flag="train")
    va_set, _ = get_data(base_args, flag="val")
    X_tr = np.asarray(tr_set.data_x, dtype=np.float32)
    X_va_only = np.asarray(va_set.data_x[base_args.seq_len :], dtype=np.float32)
    X_va_with_ctx = np.asarray(va_set.data_x, dtype=np.float32)

    t_ae = time.time()
    print(f"[{ds_key}] Training P4 IsoFullAE...", flush=True)
    ae_p4 = train_p4_isofull_ae(X_tr, X_va_only, cfg, device, seed=42)
    print(f"[{ds_key}] Training P5 Window-Anchored EquivStateAE...", flush=True)
    ae_p5 = train_window_anchored_ae(X_tr, X_va_with_ctx, cfg, device, causal_koopman=False, seed=42)
    print(f"[{ds_key}] Training P6 Window-Anchored KoopmanCausalAE...", flush=True)
    ae_p6 = train_window_anchored_ae(X_tr, X_va_with_ctx, cfg, device, causal_koopman=True, seed=42)
    print(f"[{ds_key}] Trained P4/P5/P6 AEs in {time.time() - t_ae:.1f}s", flush=True)

    # Snapshot all 4 AEs on pred_len=96 test windows
    _, te_loader_96 = get_data(base_args, flag="test")
    ae_snapshots = {
        "Official_ReLU_MAE": evaluate_ae_snapshot(ae_official, te_loader_96, 96, window_anchored=False, device=device),
        "P4_IsoFullAE": evaluate_ae_snapshot(ae_p4, te_loader_96, 96, window_anchored=False, device=device),
        "P5_EquivStateAE": evaluate_ae_snapshot(ae_p5, te_loader_96, 96, window_anchored=True, device=device),
        "P6_KoopmanCausalAE": evaluate_ae_snapshot(ae_p6, te_loader_96, 96, window_anchored=True, device=device),
    }
    for k, snap in ae_snapshots.items():
        print(
            f"  [AE {k:20s}] ReconMSE={snap['test_target_recon_mse']:.5f} | Dead={snap['dead_channel_frac']*100:.1f}% | "
            f"κ_med={snap['jacobian_cond_median']:.2f} | TTC(unc/cen)={snap['ttc_uncentered']:.3f}/{snap['ttc_centered']:.3f} | "
            f"ERank_cen={snap['erank_centered']:.1f}",
            flush=True,
        )

    ae_map = {
        "P0_RawObs": None,
        "P0_RawObs_RevIN": None,
        "P1_Official_Latent": ae_official,
        "P2_NoCosBias": ae_official,
        "P3_JacMetric": ae_official,
        "P4_IsoFullAE": ae_p4,
        "P5_EquivStateAE": ae_p5,
        "P6_KoopmanCausalAE": ae_p6,
    }

    task_results = []
    for model_name, pred_len in tasks:
        print(f"\n--- Task: {ds_key} | {model_name} | H={pred_len} ---", flush=True)
        t_args = make_exp_args(cfg, model_name=model_name, pred_len=pred_len, train_epochs=stage2_epochs, gpu_type=gpu_type)
        _, tr_loader = get_data(t_args, flag="train")
        _, va_loader = get_data(t_args, flag="val")
        _, te_loader = get_data(t_args, flag="test")

        variant_metrics = []
        for var_name in VARIANTS_ORDER:
            res = run_stage2_variant(
                variant=var_name,
                args=t_args,
                ae=ae_map[var_name],
                train_loader=tr_loader,
                val_loader=va_loader,
                test_loader=te_loader,
                device=device,
            )
            variant_metrics.append(res)
            print(
                f"  {var_name:20s} -> Test MSE={res['mse']:.4f} | MAE={res['mae']:.4f} "
                f"(Val MSE={res['val_mse']:.4f}, ep={res['actual_epochs']}, {res['time_sec']}s)",
                flush=True,
            )

        task_results.append(
            {
                "dataset": ds_key,
                "model": model_name,
                "pred_len": pred_len,
                "C": cfg["enc_in"],
                "D": cfg["d_model"],
                "variants": variant_metrics,
            }
        )

    del ae_official, ae_p4, ae_p5, ae_p6
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "dataset": ds_key,
        "C": cfg["enc_in"],
        "D": cfg["d_model"],
        "ae_snapshots": ae_snapshots,
        "tasks": task_results,
    }
