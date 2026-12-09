"""
Stage-3 Post-Hoc Adapter Training & Evaluation for Frozen LatentTSF Models.

Trains Principled Latent-AdaY (Factorized, Multiplicative, with L_Hybrid) — or
capacity-matched baselines (Obs-AdaY, Latent->Obs-AdaY) — on top of a frozen
pretrained AutoEncoder (Stage 1) and frozen pretrained LatentTSF Forecaster
(Stage 2). Supports:
  - 5 pre-experiment theoretical viability diagnostics (--pre_diagnostics)
  - Offline batch training on train or val split (--adapter_train_split)
  - Optional precomputed latent caching (--cache_latents)
  - Strictly leak-free online streaming TTA via DelayedOnlineQueue (--online)
  - Null-hypothesis negative controls (--control_mode)
  - Full observation metrics (MSE/MAE) + latent geometry (TTC, ERank) logging
"""

import csv
import json
import math
import os
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from latent_adapter import (
    DelayedOnlineQueue,
    FactorizedLatentAdaY,
    FactorizedLatentToObsAdaY,
    FactorizedObsAdaY,
    HybridLatentAdapterLoss,
    compute_latent_geometry,
    count_parameters,
    run_pre_diagnostics,
)
from my_AE import get_autoencoder
from my_MAE import MaskedAutoEncoder
from my_utils import (
    acquire_device,
    build_arg_parser,
    finalize_args,
    get_data,
    model_dict,
    set_seed,
)
from utils.metrics import metric
from utils.tools import EarlyStopping


def unwrap(module: nn.Module) -> nn.Module:
    return module.module if isinstance(module, nn.DataParallel) else module


def load_state_dict_flexible(module: nn.Module, ckpt_path: str, device: torch.device) -> None:
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    try:
        module.load_state_dict(state)
    except RuntimeError:
        # Handle DataParallel 'module.' prefix mismatch cleanly
        cleaned = {}
        for k, v in state.items():
            if k.startswith("module."):
                cleaned[k[len("module."):]] = v
            else:
                cleaned["module." + k] = v
        module.load_state_dict(cleaned)


def freeze_module(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad = False
    module.eval()


def encoder_encode(encoder: nn.Module, x: torch.Tensor, encoder_type: str, latent_norm=None) -> torch.Tensor:
    enc = unwrap(encoder)
    z = enc.encode_seq(x) if encoder_type == "MAE" else enc.encode(x)
    if latent_norm is not None:
        z = latent_norm(z)
    return z


def encoder_decode(encoder: nn.Module, z: torch.Tensor, encoder_type: str) -> torch.Tensor:
    enc = unwrap(encoder)
    return enc.decode_seq(z) if encoder_type == "MAE" else enc.decode(z)


def build_dec_inp_latent(
    z_x: torch.Tensor, label_len: int, pred_len: int, d_model: int, device: torch.device
) -> torch.Tensor:
    batch_size = z_x.size(0)
    dec_inp_pred = torch.zeros(batch_size, pred_len, d_model, dtype=z_x.dtype, device=device)
    if label_len > 0:
        return torch.cat([z_x[:, -label_len:, :], dec_inp_pred], dim=1)
    return dec_inp_pred


def build_adapter_parser():
    parser = build_arg_parser()
    grp = parser.add_argument_group("Stage-3 Latent delta-Adapter")
    grp.add_argument("--forecaster_path", type=str, required=True,
                     help="Path to frozen Stage-2 LatentTSF forecaster checkpoint.pth")
    grp.add_argument("--adapter_type", type=str, default="latent_aday",
                     choices=["latent_aday", "obs_aday", "latent_to_obs_aday"],
                     help="Adapter placement/variant")
    grp.add_argument("--adapter_form", type=str, default="mul",
                     choices=["mul", "add_scaled", "add"],
                     help="Multiplicative (default for latent_aday) or additive parameterization")
    grp.add_argument("--adapter_delta", type=float, default=0.1,
                     help="Trust-region bound delta > 0")
    grp.add_argument("--adapter_rank", type=int, default=32,
                     help="Low-rank channel bottleneck dimension r")
    grp.add_argument("--adapter_temporal_hidden", type=int, default=64,
                     help="Hidden width of temporal mixing MLP over pred_len")
    grp.add_argument("--adapter_dropout", type=float, default=0.0,
                     help="Dropout rate inside factorized adapter")
    grp.add_argument("--adapter_relu_clamp", action="store_true", default=False,
                     help="Apply ReLU projection onto R_+^D after latent_aday")

    # Hybrid loss weights
    grp.add_argument("--obs_weight", type=float, default=1.0,
                     help="Weight on observation-space MSE L_Obs inside L_Hybrid")
    grp.add_argument("--lambda_z", type=float, default=0.1,
                     help="Regularization weight lambda_Z on L_Latent inside L_Hybrid")
    grp.add_argument("--adapter_latent_mse_weight", type=float, default=1.0,
                     help="Internal MSE weight inside L_Latent (default 1.0)")
    grp.add_argument("--adapter_latent_cos_weight", type=float, default=1.0,
                     help="Internal cosine weight inside L_Latent (default 1.0)")

    # Offline adapter optimization
    grp.add_argument("--adapter_lr", type=float, default=1e-4,
                     help="Adam learning rate for offline Stage-3 adapter training")
    grp.add_argument("--adapter_weight_decay", type=float, default=0.0,
                     help="AdamW/Adam weight decay for adapter")
    grp.add_argument("--adapter_epochs", type=int, default=20,
                     help="Maximum offline training epochs for adapter")
    grp.add_argument("--adapter_patience", type=int, default=5,
                     help="Early stopping patience for offline adapter training")
    grp.add_argument("--adapter_grad_clip", type=float, default=1.0,
                     help="Max gradient norm clip during offline adapter training (<=0 disables)")
    grp.add_argument("--adapter_lradj", type=str, default="cosine",
                     choices=["cosine", "none"],
                     help="Learning rate schedule for offline adapter training")
    grp.add_argument("--adapter_train_split", type=str, default="train",
                     choices=["train", "val"],
                     help="Split used for offline adapter training (train->val ES, or val 80/20 ES)")
    grp.add_argument("--cache_latents", action="store_true", default=False,
                     help="Precompute frozen (z_pred, y_pred, z_y, y) once for fast offline training")

    # Online streaming TTA
    grp.add_argument("--online", action="store_true", default=False,
                     help="Enable strictly leak-free online streaming TTA on test split")
    grp.add_argument("--online_from_scratch", action="store_true", default=False,
                     help="Start online TTA from fresh zero-init adapter instead of offline checkpoint")
    grp.add_argument("--online_lr", type=float, default=1e-5,
                     help="Adam learning rate for online streaming updates")
    grp.add_argument("--online_grad_clip", type=float, default=0.1,
                     help="Gradient norm clip for online updates")

    # Diagnostics, controls & logging
    grp.add_argument("--pre_diagnostics", action="store_true", default=False,
                     help="Run 5 pre-experiment theoretical viability checks on val split")
    grp.add_argument("--diag_max_batches", type=int, default=16,
                     help="Maximum validation batches used for pre-diagnostics")
    grp.add_argument("--control_mode", type=str, default="none",
                     choices=["none", "random_noise", "shuffled_target"],
                     help="Negative control mode for null-hypothesis testing")
    grp.add_argument("--adapter_result_csv", type=str, default="adapter_results.csv",
                     help="CSV path for structured Stage-3 adapter metrics")
    grp.add_argument("--adapter_result_txt", type=str, default="result/adapter_result.txt",
                     help="Text log path for Stage-3 adapter metrics")
    grp.add_argument("--use_wandb", action="store_true", default=False,
                     help="Opt-in WandB logging (disabled by default)")
    return parser


def build_adapter(args, c_out_eff: int) -> nn.Module:
    if args.adapter_type == "latent_aday":
        return FactorizedLatentAdaY(
            pred_len=args.pred_len,
            d_model=args.d_model,
            delta=args.adapter_delta,
            rank=args.adapter_rank,
            temporal_hidden=args.adapter_temporal_hidden,
            dropout=args.adapter_dropout,
            form=args.adapter_form,
            relu_clamp=args.adapter_relu_clamp,
        )
    elif args.adapter_type == "obs_aday":
        obs_form = "mul" if args.adapter_form == "mul" else "add"
        return FactorizedObsAdaY(
            pred_len=args.pred_len,
            c_out=c_out_eff,
            delta=args.adapter_delta,
            rank=args.adapter_rank,
            temporal_hidden=args.adapter_temporal_hidden,
            dropout=args.adapter_dropout,
            form=obs_form,
        )
    elif args.adapter_type == "latent_to_obs_aday":
        obs_form = "mul" if args.adapter_form == "mul" else "add"
        return FactorizedLatentToObsAdaY(
            pred_len=args.pred_len,
            d_model=args.d_model,
            c_out=c_out_eff,
            delta=args.adapter_delta,
            rank=args.adapter_rank,
            temporal_hidden=args.adapter_temporal_hidden,
            dropout=args.adapter_dropout,
            form=obs_form,
        )
    raise ValueError(f"Unknown adapter_type: {args.adapter_type}")


def apply_adapter_step(
    adapter: nn.Module,
    adapter_type: str,
    encoder: nn.Module,
    encoder_type: str,
    z_pred: torch.Tensor,
    y_pred_base: torch.Tensor,
    f_dim: int,
    random_noise_control: bool = False,
    delta: float = 0.1,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Applies adapter to frozen Stage-2 outputs and returns (y_tilde, z_tilde_or_None).
    """
    if random_noise_control:
        if adapter_type == "latent_aday":
            noise = (torch.rand_like(z_pred) * 2.0 - 1.0) * delta
            z_tilde = z_pred * (1.0 + noise)
            y_tilde = encoder_decode(encoder, z_tilde, encoder_type)[:, :, f_dim:]
            return y_tilde, z_tilde
        else:
            noise = (torch.rand_like(y_pred_base) * 2.0 - 1.0) * delta
            return y_pred_base + noise, None

    if adapter_type == "latent_aday":
        z_tilde = adapter(z_pred)
        y_tilde = encoder_decode(encoder, z_tilde, encoder_type)[:, :, f_dim:]
        return y_tilde, z_tilde
    elif adapter_type == "obs_aday":
        y_tilde = adapter(y_pred_base)
        return y_tilde, None
    elif adapter_type == "latent_to_obs_aday":
        y_tilde = adapter(z_pred, y_pred_base)
        return y_tilde, None
    raise ValueError(f"Unknown adapter_type: {adapter_type}")


@torch.no_grad()
def forward_frozen_stage2(
    encoder: nn.Module,
    forecaster: nn.Module,
    batch_x: torch.Tensor,
    batch_y: torch.Tensor,
    batch_x_mark: torch.Tensor,
    batch_y_mark: torch.Tensor,
    args,
    device: torch.device,
    latent_norm=None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Runs frozen Stage-1 Encoder + frozen Stage-2 Forecaster + frozen Decoder.
    Returns (z_pred, y_pred_base, z_y, y_target_sliced).
    """
    f_dim = -1 if args.features == "MS" else 0
    y_target_full = batch_y[:, -args.pred_len:, :]
    z_x = encoder_encode(encoder, batch_x, args.encoder_type, latent_norm)
    z_y = encoder_encode(encoder, y_target_full, args.encoder_type, None)
    dec_inp = build_dec_inp_latent(z_x, args.label_len, args.pred_len, args.d_model, device)
    z_pred = forecaster(z_x, batch_x_mark, dec_inp, batch_y_mark)[:, -args.pred_len:, :]
    y_pred_base = encoder_decode(encoder, z_pred, args.encoder_type)[:, :, f_dim:]
    y_target = y_target_full[:, :, f_dim:]
    return z_pred, y_pred_base, z_y, y_target


@torch.no_grad()
def build_cached_loader(
    encoder: nn.Module,
    forecaster: nn.Module,
    data_loader: DataLoader,
    args,
    device: torch.device,
    latent_norm=None,
    shuffle: bool = False,
) -> Tuple[DataLoader, torch.Tensor]:
    """
    Precomputes (z_pred, y_pred_base, z_y, y_target) on CPU and returns a
    TensorDataset DataLoader plus per-channel latent std of z_y.
    """
    zp_all, yp_all, zy_all, yt_all = [], [], [], []
    for batch_x, batch_y, batch_x_mark, batch_y_mark in data_loader:
        batch_x = batch_x.float().to(device)
        batch_y = batch_y.float().to(device)
        batch_x_mark = batch_x_mark.float().to(device)
        batch_y_mark = batch_y_mark.float().to(device)
        z_pred, y_pred_base, z_y, y_target = forward_frozen_stage2(
            encoder, forecaster, batch_x, batch_y, batch_x_mark, batch_y_mark, args, device, latent_norm
        )
        zp_all.append(z_pred.cpu())
        yp_all.append(y_pred_base.cpu())
        zy_all.append(z_y.cpu())
        yt_all.append(y_target.cpu())

    zp = torch.cat(zp_all, dim=0)
    yp = torch.cat(yp_all, dim=0)
    zy = torch.cat(zy_all, dim=0)
    yt = torch.cat(yt_all, dim=0)
    z_std = zy.reshape(-1, zy.shape[-1]).std(dim=0)

    ds = TensorDataset(zp, yp, zy, yt)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, drop_last=False)
    return loader, z_std


@torch.no_grad()
def compute_latent_std_streaming(
    encoder: nn.Module, data_loader: DataLoader, args, device: torch.device
) -> torch.Tensor:
    sum_z = torch.zeros(args.d_model, dtype=torch.float64)
    sum_z2 = torch.zeros(args.d_model, dtype=torch.float64)
    count = 0
    for _, batch_y, _, _ in data_loader:
        y_target = batch_y[:, -args.pred_len:, :].float().to(device)
        z_y = encoder_encode(encoder, y_target, args.encoder_type, None).reshape(-1, args.d_model).double().cpu()
        sum_z += z_y.sum(dim=0)
        sum_z2 += (z_y * z_y).sum(dim=0)
        count += z_y.shape[0]
    mean = sum_z / max(count, 1)
    var = (sum_z2 / max(count, 1) - mean * mean).clamp_min(0.0)
    return torch.sqrt(var).float()


@torch.no_grad()
def evaluate_split(
    encoder: nn.Module,
    forecaster: nn.Module,
    data_loader: DataLoader,
    args,
    device: torch.device,
    adapter: Optional[nn.Module] = None,
    criterion: Optional[HybridLatentAdapterLoss] = None,
    latent_norm=None,
    cached: bool = False,
    random_noise_control: bool = False,
) -> Dict[str, float]:
    encoder.eval()
    forecaster.eval()
    if adapter is not None:
        adapter.eval()

    f_dim = -1 if args.features == "MS" else 0
    preds_y, trues_y = [], []
    preds_z, trues_z = [], []
    loss_totals = []

    for batch in data_loader:
        if cached:
            z_pred, y_pred_base, z_y, y_target = [t.to(device) for t in batch]
        else:
            batch_x, batch_y, batch_x_mark, batch_y_mark = batch
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_x_mark = batch_x_mark.float().to(device)
            batch_y_mark = batch_y_mark.float().to(device)
            z_pred, y_pred_base, z_y, y_target = forward_frozen_stage2(
                encoder, forecaster, batch_x, batch_y, batch_x_mark, batch_y_mark, args, device, latent_norm
            )

        if adapter is None:
            y_out = y_pred_base
            z_out = z_pred
        else:
            y_out, z_tilde = apply_adapter_step(
                adapter,
                args.adapter_type,
                encoder,
                args.encoder_type,
                z_pred,
                y_pred_base,
                f_dim,
                random_noise_control=random_noise_control,
                delta=args.adapter_delta,
            )
            # For obs-only adapters, re-encode y_out if features == 'M' to measure re-encoded latent coherence
            if z_tilde is not None:
                z_out = z_tilde
            elif args.features == "M":
                z_out = encoder_encode(encoder, y_out, args.encoder_type, None)
            else:
                z_out = z_pred

        if criterion is not None:
            loss_dict = criterion(
                y_out,
                y_target,
                z_out if (adapter is not None and args.adapter_type == "latent_aday") else None,
                z_y if (adapter is not None and args.adapter_type == "latent_aday") else None,
            )
            loss_totals.append(float(loss_dict["total"].item()))

        preds_y.append(y_out.cpu().numpy())
        trues_y.append(y_target.cpu().numpy())
        preds_z.append(z_out.cpu())
        trues_z.append(z_y.cpu())

    preds_y_np = np.concatenate(preds_y, axis=0)
    trues_y_np = np.concatenate(trues_y, axis=0)
    mae, mse, rmse, mape, mspe = metric(preds_y_np, trues_y_np)

    geom = compute_latent_geometry(torch.cat(preds_z, dim=0), torch.cat(trues_z, dim=0))
    out = {
        "obs_mae": float(mae),
        "obs_mse": float(mse),
        "obs_rmse": float(rmse),
        "obs_mape": float(mape),
        "obs_mspe": float(mspe),
        "val_objective": float(np.mean(loss_totals)) if loss_totals else float(mse),
    }
    out.update(geom)
    return out


def evaluate_online_streaming(
    encoder: nn.Module,
    forecaster: nn.Module,
    test_data,
    adapter: nn.Module,
    criterion: HybridLatentAdapterLoss,
    args,
    device: torch.device,
    latent_norm=None,
    cached_test_tensors: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Dict[str, float]:
    """
    Strictly leak-free online streaming TTA evaluation on test_data (batch_size=1,
    shuffle=False). Predicts and records each window BEFORE enqueuing it, and only
    updates adapter weights on past windows whose full pred_len horizon has elapsed.

    If `cached_test_tensors = (z_pred_all, y_pred_all, z_y_all, y_target_all)` is
    provided (precomputed sequentially with frozen encoder/forecaster), avoids
    redundant Stage-1/Stage-2 forward passes with bit-for-bit identical results.
    """
    encoder.eval()
    forecaster.eval()
    f_dim = -1 if args.features == "MS" else 0

    queue = DelayedOnlineQueue(pred_len=args.pred_len)
    optimizer = torch.optim.Adam(adapter.parameters(), lr=args.online_lr)

    preds_y, trues_y = [], []
    preds_z, trues_z = [], []
    n_updates = 0
    step_stride = getattr(args, "step", 1)

    if cached_test_tensors is not None:
        zp_all, yp_all, zy_all, yt_all = cached_test_tensors
        total_steps = zp_all.shape[0]
        iterator = range(total_steps)
    else:
        online_loader = DataLoader(test_data, batch_size=1, shuffle=False, drop_last=False, num_workers=0)
        iterator = enumerate(online_loader)

    for item in iterator:
        if cached_test_tensors is not None:
            idx = item
            origin_idx = idx * step_stride + args.seq_len
            z_pred = zp_all[idx : idx + 1].to(device)
            y_pred_base = yp_all[idx : idx + 1].to(device)
            z_y = zy_all[idx : idx + 1].to(device)
            y_target = yt_all[idx : idx + 1].to(device)
        else:
            idx, (batch_x, batch_y, batch_x_mark, batch_y_mark) = item
            origin_idx = idx * step_stride + args.seq_len
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_x_mark = batch_x_mark.float().to(device)
            batch_y_mark = batch_y_mark.float().to(device)

        # 1. Predict strictly BEFORE any update at this timestamp
        adapter.eval()
        with torch.no_grad():
            if cached_test_tensors is None:
                z_pred, y_pred_base, z_y, y_target = forward_frozen_stage2(
                    encoder, forecaster, batch_x, batch_y, batch_x_mark, batch_y_mark, args, device, latent_norm
                )
            y_out, z_tilde = apply_adapter_step(
                adapter,
                args.adapter_type,
                encoder,
                args.encoder_type,
                z_pred,
                y_pred_base,
                f_dim,
                random_noise_control=(args.control_mode == "random_noise"),
                delta=args.adapter_delta,
            )
            if z_tilde is not None:
                z_out = z_tilde
            elif args.features == "M":
                z_out = encoder_encode(encoder, y_out, args.encoder_type, None)
            else:
                z_out = z_pred

        preds_y.append(y_out.detach().cpu().numpy())
        trues_y.append(y_target.detach().cpu().numpy())
        preds_z.append(z_out.detach().cpu())
        trues_z.append(z_y.detach().cpu())

        # 2. Enqueue current window (will remain sealed until origin + pred_len <= future_origin)
        queue.push(origin_idx, z_pred, y_pred_base, y_target, z_y)

        # 3. Adapt ONLY on strictly matured past windows
        ready = queue.pop_ready(origin_idx)
        if ready and args.control_mode != "random_noise":
            adapter.train()
            for rec in ready:
                optimizer.zero_grad(set_to_none=True)
                rec_zp = rec.z_pred.to(device)
                rec_yp = rec.y_pred.to(device)
                rec_yt = rec.y_true.to(device)
                rec_zy = rec.z_y.to(device)

                y_upd, z_upd = apply_adapter_step(
                    adapter,
                    args.adapter_type,
                    encoder,
                    args.encoder_type,
                    rec_zp,
                    rec_yp,
                    f_dim,
                )
                loss_dict = criterion(
                    y_upd,
                    rec_yt,
                    z_upd if args.adapter_type == "latent_aday" else None,
                    rec_zy if args.adapter_type == "latent_aday" else None,
                )
                loss_dict["total"].backward()
                if args.online_grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(adapter.parameters(), args.online_grad_clip)
                optimizer.step()
                n_updates += 1

    preds_y_np = np.concatenate(preds_y, axis=0)
    trues_y_np = np.concatenate(trues_y, axis=0)
    mae, mse, rmse, mape, mspe = metric(preds_y_np, trues_y_np)
    geom = compute_latent_geometry(torch.cat(preds_z, dim=0), torch.cat(trues_z, dim=0))
    out = {
        "obs_mae": float(mae),
        "obs_mse": float(mse),
        "obs_rmse": float(rmse),
        "obs_mape": float(mape),
        "obs_mspe": float(mspe),
        "online_updates": int(n_updates),
    }
    out.update(geom)
    return out


def save_adapter_csv(csv_path: str, row: Dict[str, object]) -> None:
    file_exists = os.path.exists(csv_path)
    parent = os.path.dirname(csv_path)
    if parent and not os.path.exists(parent):
        os.makedirs(parent)
    fieldnames = list(row.keys())
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = build_adapter_parser()
    args = finalize_args(parser.parse_args())
    set_seed(args.seed)
    device = acquire_device(args)

    if not args.autoencoder_path or not os.path.exists(args.autoencoder_path):
        raise FileNotFoundError(f"AutoEncoder checkpoint not found: {args.autoencoder_path}")
    if not os.path.exists(args.forecaster_path):
        raise FileNotFoundError(f"Forecaster checkpoint not found: {args.forecaster_path}")

    # Load datasets
    train_data, train_loader = get_data(args, flag="train")
    valid_data, valid_loader = get_data(args, flag="val")
    test_data, test_loader = get_data(args, flag="test")

    if args.adapter_train_split == "val":
        n_val = len(valid_data)
        split_idx = max(1, int(0.8 * n_val))
        adapt_train_ds = Subset(valid_data, list(range(0, split_idx)))
        adapt_val_ds = Subset(valid_data, list(range(split_idx, n_val)))
        adapt_train_loader = DataLoader(adapt_train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
        adapt_val_loader = DataLoader(adapt_val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)
    else:
        adapt_train_loader = train_loader
        adapt_val_loader = valid_loader

    # Build & freeze Stage-1 AutoEncoder
    if args.encoder_type == "MAE":
        encoder = MaskedAutoEncoder(args).float()
    else:
        encoder = get_autoencoder(args).float()
    encoder.to(device)
    load_state_dict_flexible(encoder, args.autoencoder_path, device)
    freeze_module(encoder)

    # Build & freeze Stage-2 Forecaster (operates on d_model latent channels)
    orig_enc_in, orig_dec_in, orig_c_out = args.enc_in, args.dec_in, args.c_out
    args.enc_in = args.d_model
    args.dec_in = args.d_model
    args.c_out = args.d_model
    forecaster = model_dict[args.model].Model(args).float().to(device)
    args.enc_in, args.dec_in, args.c_out = orig_enc_in, orig_dec_in, orig_c_out

    load_state_dict_flexible(forecaster, args.forecaster_path, device)
    freeze_module(forecaster)

    latent_norm = (
        nn.LayerNorm(args.d_model, elementwise_affine=False).to(device)
        if getattr(args, "use_latent_norm", False)
        else None
    )

    setting = (
        f"Adapter_{args.adapter_type}_{args.adapter_form}_{args.model}_{args.data}"
        f"_sl{args.seq_len}_pl{args.pred_len}_dm{args.d_model}"
        f"_d{args.adapter_delta}_r{args.adapter_rank}_lz{args.lambda_z}"
        f"_ow{args.obs_weight}_sp{args.adapter_train_split}_{args.control_mode}_{args.des}"
    )
    ckpt_dir = os.path.join(args.checkpoints, setting)
    result_dir = os.path.join("./result", setting)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)

    f_dim = -1 if args.features == "MS" else 0
    c_out_eff = 1 if args.features == "MS" else args.c_out

    # 1. Optional pre-experiment viability diagnostics
    if args.pre_diagnostics:
        print(">>> Running 5 theoretical viability pre-diagnostics on val split...")
        diag = run_pre_diagnostics(
            encoder=encoder,
            forecaster=forecaster,
            data_loader=valid_loader,
            device=device,
            pred_len=args.pred_len,
            delta=args.adapter_delta,
            label_len=args.label_len,
            encoder_type=args.encoder_type,
            latent_norm=latent_norm,
            f_dim=f_dim,
            max_batches=args.diag_max_batches,
        )
        diag_path = os.path.join(result_dir, "diagnostics.json")
        with open(diag_path, "w") as f:
            json.dump(diag, f, indent=2)
        print(f"Saved pre-diagnostics to {diag_path}")
        print(json.dumps(diag, indent=2))

    # 2. Optional latent caching for fast offline Stage-3 training
    cached_train_loader, cached_val_loader, cached_test_loader = None, None, None
    z_std = None
    if args.cache_latents:
        print(">>> Caching frozen Stage-2 latent predictions for fast Stage-3 training...")
        t_cache = time.time()
        cached_train_loader, z_std = build_cached_loader(
            encoder, forecaster, adapt_train_loader, args, device, latent_norm, shuffle=True
        )
        cached_val_loader, _ = build_cached_loader(
            encoder, forecaster, adapt_val_loader, args, device, latent_norm, shuffle=False
        )
        cached_test_loader, _ = build_cached_loader(
            encoder, forecaster, test_loader, args, device, latent_norm, shuffle=False
        )
        print(f"Cached train/val/test latents in {time.time() - t_cache:.2f}s")

    # 3. Evaluate frozen Stage-2 baseline
    print(">>> Evaluating Frozen Base-LatentTSF baseline on test split...")
    base_test = evaluate_split(
        encoder,
        forecaster,
        cached_test_loader if args.cache_latents else test_loader,
        args,
        device,
        adapter=None,
        latent_norm=latent_norm,
        cached=args.cache_latents,
    )
    print(
        f"[Base-LatentTSF] Test Obs MSE: {base_test['obs_mse']:.6f} | MAE: {base_test['obs_mae']:.6f} "
        f"| Latent MSE: {base_test['latent_mse']:.6f} | Cos: {base_test['latent_cos_sim']:.5f} "
        f"| TTC: {base_test['ttc_pred']:.5f} | ERank: {base_test['erank_pred']:.2f}"
    )

    # 4. Build Stage-3 adapter
    adapter = build_adapter(args, c_out_eff).float().to(device)
    if args.adapter_type == "latent_aday" and args.adapter_form == "add_scaled":
        if z_std is None:
            z_std = compute_latent_std_streaming(encoder, adapt_train_loader, args, device)
        adapter.set_latent_std(z_std)

    n_adapter_params = count_parameters(adapter, trainable_only=True)
    n_backbone_params = count_parameters(forecaster, trainable_only=False)
    print(
        f"Adapter: {args.adapter_type} ({args.adapter_form}) | "
        f"params={n_adapter_params:,} ({100.0 * n_adapter_params / max(n_backbone_params, 1):.2f}% of backbone {n_backbone_params:,})"
    )

    criterion = HybridLatentAdapterLoss(
        obs_weight=args.obs_weight,
        lambda_z=args.lambda_z,
        latent_mse_weight=args.adapter_latent_mse_weight,
        latent_cos_weight=args.adapter_latent_cos_weight,
    )

    # 5. Offline Stage-3 training (skipped for random_noise control)
    train_start = time.time()
    best_ckpt_path = os.path.join(ckpt_dir, "checkpoint.pth")
    actual_epochs = 0

    if args.control_mode != "random_noise" and args.adapter_epochs > 0:
        optimizer = torch.optim.Adam(
            adapter.parameters(), lr=args.adapter_lr, weight_decay=args.adapter_weight_decay
        )
        early_stopping = EarlyStopping(patience=args.adapter_patience, verbose=True)

        tr_loader = cached_train_loader if args.cache_latents else adapt_train_loader
        va_loader = cached_val_loader if args.cache_latents else adapt_val_loader

        for epoch in range(args.adapter_epochs):
            actual_epochs = epoch + 1
            adapter.train()
            ep_total, ep_obs, ep_lat = [], [], []

            for batch in tr_loader:
                optimizer.zero_grad(set_to_none=True)
                if args.cache_latents:
                    z_pred, y_pred_base, z_y, y_target = [t.to(device) for t in batch]
                else:
                    batch_x, batch_y, batch_x_mark, batch_y_mark = batch
                    batch_x = batch_x.float().to(device)
                    batch_y = batch_y.float().to(device)
                    batch_x_mark = batch_x_mark.float().to(device)
                    batch_y_mark = batch_y_mark.float().to(device)
                    z_pred, y_pred_base, z_y, y_target = forward_frozen_stage2(
                        encoder, forecaster, batch_x, batch_y, batch_x_mark, batch_y_mark, args, device, latent_norm
                    )

                if args.control_mode == "shuffled_target" and y_target.size(0) > 1:
                    perm = torch.randperm(y_target.size(0), device=device)
                    y_target = y_target[perm]
                    z_y = z_y[perm]

                y_tilde, z_tilde = apply_adapter_step(
                    adapter, args.adapter_type, encoder, args.encoder_type, z_pred, y_pred_base, f_dim
                )
                loss_dict = criterion(
                    y_tilde,
                    y_target,
                    z_tilde if args.adapter_type == "latent_aday" else None,
                    z_y if args.adapter_type == "latent_aday" else None,
                )
                loss_dict["total"].backward()
                if args.adapter_grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(adapter.parameters(), args.adapter_grad_clip)
                optimizer.step()

                ep_total.append(float(loss_dict["total"].item()))
                ep_obs.append(float(loss_dict["obs"].item()))
                ep_lat.append(float(loss_dict["latent"].item()))

            val_metrics = evaluate_split(
                encoder,
                forecaster,
                va_loader,
                args,
                device,
                adapter=adapter,
                criterion=criterion,
                latent_norm=latent_norm,
                cached=args.cache_latents,
            )
            print(
                f"Epoch {epoch + 1:02d}/{args.adapter_epochs} | "
                f"Train total={np.mean(ep_total):.5f} (obs={np.mean(ep_obs):.5f}, lat={np.mean(ep_lat):.5f}) | "
                f"Val Obs MSE={val_metrics['obs_mse']:.6f}, MAE={val_metrics['obs_mae']:.6f}, "
                f"LatMSE={val_metrics['latent_mse']:.6f}, TTC={val_metrics['ttc_pred']:.5f}"
            )

            # Early stop on validation observation MSE (our primary downstream metric)
            early_stopping(val_metrics["obs_mse"], adapter, ckpt_dir)
            if early_stopping.early_stop:
                print("Early stopping triggered.")
                break

            if args.adapter_lradj == "cosine":
                new_lr = args.adapter_lr * 0.5 * (1.0 + math.cos((epoch + 1) / args.adapter_epochs * math.pi))
                for pg in optimizer.param_groups:
                    pg["lr"] = new_lr

        if os.path.exists(best_ckpt_path):
            adapter.load_state_dict(torch.load(best_ckpt_path, map_location=device))
    train_secs = time.time() - train_start

    # 6. Offline Test Evaluation
    off_test = evaluate_split(
        encoder,
        forecaster,
        cached_test_loader if args.cache_latents else test_loader,
        args,
        device,
        adapter=adapter,
        criterion=criterion,
        latent_norm=latent_norm,
        cached=args.cache_latents,
        random_noise_control=(args.control_mode == "random_noise"),
    )
    delta_mse_pct = 100.0 * (off_test["obs_mse"] - base_test["obs_mse"]) / max(base_test["obs_mse"], 1e-12)
    delta_mae_pct = 100.0 * (off_test["obs_mae"] - base_test["obs_mae"]) / max(base_test["obs_mae"], 1e-12)
    print(
        f"[Offline {args.adapter_type}] Test Obs MSE: {off_test['obs_mse']:.6f} ({delta_mse_pct:+.2f}%) | "
        f"MAE: {off_test['obs_mae']:.6f} ({delta_mae_pct:+.2f}%) | "
        f"Latent MSE: {off_test['latent_mse']:.6f} | Cos: {off_test['latent_cos_sim']:.5f} | "
        f"TTC: {off_test['ttc_pred']:.5f} | ERank: {off_test['erank_pred']:.2f}"
    )

    # 7. Optional Online Streaming TTA Evaluation
    on_test = None
    if args.online:
        print(">>> Running leak-free online streaming TTA evaluation on test split...")
        if args.online_from_scratch:
            adapter = build_adapter(args, c_out_eff).float().to(device)
            if args.adapter_type == "latent_aday" and args.adapter_form == "add_scaled" and z_std is not None:
                adapter.set_latent_std(z_std)
        cached_test_tensors = cached_test_loader.dataset.tensors if args.cache_latents and cached_test_loader is not None else None
        on_test = evaluate_online_streaming(
            encoder,
            forecaster,
            test_data,
            adapter,
            criterion,
            args,
            device,
            latent_norm=latent_norm,
            cached_test_tensors=cached_test_tensors,
        )
        on_dmse = 100.0 * (on_test["obs_mse"] - base_test["obs_mse"]) / max(base_test["obs_mse"], 1e-12)
        on_dmae = 100.0 * (on_test["obs_mae"] - base_test["obs_mae"]) / max(base_test["obs_mae"], 1e-12)
        print(
            f"[Online  {args.adapter_type}] Test Obs MSE: {on_test['obs_mse']:.6f} ({on_dmse:+.2f}%) | "
            f"MAE: {on_test['obs_mae']:.6f} ({on_dmae:+.2f}%) | "
            f"Updates: {on_test['online_updates']} | TTC: {on_test['ttc_pred']:.5f}"
        )

    # 8. Save structured results
    row = {
        "setting": setting,
        "dataset": args.data_path.split(".")[0],
        "model": args.model,
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "d_model": args.d_model,
        "adapter_type": args.adapter_type,
        "adapter_form": args.adapter_form,
        "delta": args.adapter_delta,
        "rank": args.adapter_rank,
        "obs_weight": args.obs_weight,
        "lambda_z": args.lambda_z,
        "train_split": args.adapter_train_split,
        "control_mode": args.control_mode,
        "adapter_params": n_adapter_params,
        "backbone_params": n_backbone_params,
        "actual_epochs": actual_epochs,
        "train_seconds": round(train_secs, 2),
        "base_obs_mse": base_test["obs_mse"],
        "base_obs_mae": base_test["obs_mae"],
        "base_latent_mse": base_test["latent_mse"],
        "base_ttc": base_test["ttc_pred"],
        "base_erank": base_test["erank_pred"],
        "offline_obs_mse": off_test["obs_mse"],
        "offline_obs_mae": off_test["obs_mae"],
        "offline_delta_mse_pct": delta_mse_pct,
        "offline_latent_mse": off_test["latent_mse"],
        "offline_ttc": off_test["ttc_pred"],
        "offline_erank": off_test["erank_pred"],
        "online_obs_mse": on_test["obs_mse"] if on_test else None,
        "online_obs_mae": on_test["obs_mae"] if on_test else None,
        "online_delta_mse_pct": (
            100.0 * (on_test["obs_mse"] - base_test["obs_mse"]) / max(base_test["obs_mse"], 1e-12)
            if on_test
            else None
        ),
        "online_ttc": on_test["ttc_pred"] if on_test else None,
        "online_updates": on_test["online_updates"] if on_test else 0,
    }
    save_adapter_csv(args.adapter_result_csv, row)

    txt_dir = os.path.dirname(args.adapter_result_txt)
    if txt_dir and not os.path.exists(txt_dir):
        os.makedirs(txt_dir)
    with open(args.adapter_result_txt, "a") as f:
        f.write(setting + "\n")
        f.write(
            f"Base   | MSE: {base_test['obs_mse']:.6f}, MAE: {base_test['obs_mae']:.6f}, "
            f"LatMSE: {base_test['latent_mse']:.6f}, TTC: {base_test['ttc_pred']:.5f}\n"
        )
        f.write(
            f"Offline| MSE: {off_test['obs_mse']:.6f} ({delta_mse_pct:+.2f}%), MAE: {off_test['obs_mae']:.6f}, "
            f"LatMSE: {off_test['latent_mse']:.6f}, TTC: {off_test['ttc_pred']:.5f}\n"
        )
        if on_test:
            on_dmse = 100.0 * (on_test["obs_mse"] - base_test["obs_mse"]) / max(base_test["obs_mse"], 1e-12)
            f.write(
                f"Online | MSE: {on_test['obs_mse']:.6f} ({on_dmse:+.2f}%), MAE: {on_test['obs_mae']:.6f}, "
                f"Updates: {on_test['online_updates']}, TTC: {on_test['ttc_pred']:.5f}\n"
            )
        f.write("\n")

    print(f"Saved adapter results to {args.adapter_result_csv} and {args.adapter_result_txt}")


if __name__ == "__main__":
    main()
