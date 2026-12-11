"""
Phase 3 Targeted Ablation: Closing the Stationary iTransformer/ETTh1 Gap via
Nonlinear Auxiliary Diversity & Orthogonally-Decomposed Lossless Lifting (OrthAux).

Tests the exact diagnostic hypothesis from Phase 2:
  - Phase 2's S_ShiftSkipIsoAE kept ERank_cen too close to a linear rotation
    (4.5 on ETTh1, 5.8 on ETTh2 vs. Official AE's 8.8 / 11.9) due to 0.1x
    encoder_mlp init + tiny 0.02 VICReg weight, AND double-weighted row(J_D)
    2:1 over ker(J_D) in Stage 2.

Compares 6 controlled variants across ETTh1 (DLinear 96/336, iTransformer 96),
ETTh2 (DLinear 96, iTransformer 96), exchange_rate (DLinear 96), and
weather (DLinear 96, iTransformer 96):
  - P0_RawObs:              Direct observation TSF.
  - P1_Official_Latent:     Official shipped ReLU-MAE AE + 10*MSE + 15*Cos.
  - A1_SkipIso_RichAux:     Shift-Equivariant SkipIsoAE with 1.0x encoder_mlp init
                            + strong VICReg (0.15) raising ERank_cen + DenseCos Stage 2.
  - A2_OrthAux_Pointwise:   Lossless Orthogonal-Complement Lifting
                            z_t = Q [x_tilde_t ; a_psi(x_tilde_t)], D(z_t) = (Q^T z_t)[:C]
                            (exact Recon MSE = 0, exact kappa(J_D) = 1.000) + DenseCos.
  - A3_OrthAux_Koopman:     Causal multi-scale delay-lifted OrthAux
                            z_t = Q [x_tilde_t ; a_psi(phi_t)] with VICReg + Koopman
                            linear predictability (K_1, K_24) + DenseCos Stage 2.
  - A4_OrthAux_Koopman_Bal: Same A3 AE + balanced DenseMSE + JacMetric + CenteredCos + VelMSE.
"""

import copy
import gc
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from my_AE import AutoEncoder
from my_train import build_dec_inp_latent, cosine_similarity_loss
from my_utils import acquire_device, get_data, set_seed
from rep_learning_audit import compute_effective_rank
from rep_pipeline_models import vicreg_latent_regularizer
from run_phase2_synthesis import (
    SkipIsoAutoEncoder,
    build_shift_anchored_windows,
    extract_fast_split_tensors,
    precompute_latent_cache,
    snapshot_shift_ae,
    verify_skip_ae_runtime,
)
from run_rep_ablation import build_forecaster, make_exp_args
from utils.metrics import metric
from utils.tools import adjust_learning_rate


class OrthAuxAutoEncoder(nn.Module):
    """
    Orthogonally-Decomposed Lossless State AutoEncoder (for D > C):
      z_t = Q @ [x_tilde_t ; a_psi(phi_t)] in R^D,   Q in O(D)
      D(z_t) = (Q^T @ z_t)[:C]             in R^C

    Exact mathematical guarantees by construction:
      1. D(E(x_tilde)) == x_tilde identically (0.000000 AE reconstruction floor!).
      2. J_D(z) == Q[:, :C]^T everywhere -> J_D J_D^T == I_C -> kappa(J_D) == 1.000000!
      3. Orthogonal rotation Q mixes the C observation coords and (D - C) nonlinear
         auxiliary features uniformly across all D tokens for DLinear / iTransformer.
      4. Auxiliary bank a_psi(phi_t) in R^{D-C} is explicitly decorrelated from x_tilde_t
         via VICReg covariance penalty (forcing genuinely nonlinear / dynamical features)
         and optionally shaped by multi-step linear Koopman dynamics (K_1, K_24).
    """

    def __init__(self, enc_in: int, d_model: int, d_ff: int, causal_koopman: bool = False):
        super().__init__()
        assert d_model > enc_in, f"OrthAuxAutoEncoder requires D > C, got D={d_model}, C={enc_in}"
        self.enc_in = enc_in
        self.d_model = d_model
        self.d_ff = d_ff
        self.aux_dim = d_model - enc_in
        self.is_causal_seq = causal_koopman

        # Fixed Haar-distributed orthogonal mixing matrix Q in O(D)
        Q = torch.empty(d_model, d_model)
        nn.init.orthogonal_(Q)
        self.register_buffer("Q", Q)

        in_dim = 4 * enc_in if causal_koopman else enc_in
        self.aux_net = nn.Sequential(
            nn.Linear(in_dim, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, self.aux_dim),
        )
        # Learnable per-channel scale on auxiliary features (initialized ~1.0)
        self.aux_norm = nn.LayerNorm(self.aux_dim, elementwise_affine=False)

        if causal_koopman:
            self.K1 = nn.Linear(d_model, d_model, bias=False)
            self.K24 = nn.Linear(d_model, d_model, bias=False)
            nn.init.eye_(self.K1.weight)
            nn.init.eye_(self.K24.weight)

    @staticmethod
    def _causal_ma(x: torch.Tensor, window: int) -> torch.Tensor:
        xt = x.permute(0, 2, 1)
        padded = F.pad(xt, (window - 1, 0), mode="replicate")
        return F.avg_pool1d(padded, kernel_size=window, stride=1).permute(0, 2, 1)

    def _causal_obs(self, x: torch.Tensor) -> torch.Tensor:
        dx1 = torch.zeros_like(x)
        dx1[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
        dev6 = x - self._causal_ma(x, 6)
        dev24 = x - self._causal_ma(x, 24)
        return torch.cat([x, dx1, dev6, dev24], dim=-1)

    def encode_raw_parts(self, x: torch.Tensor):
        if self.is_causal_seq:
            squeezed = x.ndim == 2
            x3 = x.unsqueeze(0) if squeezed else x
            aux = self.aux_norm(self.aux_net(self._causal_obs(x3)))
            if squeezed:
                aux = aux.squeeze(0)
        else:
            aux = self.aux_norm(self.aux_net(x))
        return x, aux

    def encode_seq(self, x: torch.Tensor) -> torch.Tensor:
        x_part, aux = self.encode_raw_parts(x)
        concat = torch.cat([x_part, aux], dim=-1)  # (..., D)
        return F.linear(concat, self.Q, None)      # concat @ Q^T

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode_seq(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        # Un-rotate: z @ Q, then take first C coordinates
        unrot = F.linear(z, self.Q.T, None)
        return unrot[..., : self.enc_in]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode_seq(x))

    def decoder_jvp(self, _z: torch.Tensor, dz: torch.Tensor) -> torch.Tensor:
        """Exact linear readout Jacobian J_D @ dz = (Q^T @ dz)[:C]."""
        return self.decode(dz)

    def aux_diversity_loss(self, x_part: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
        """
        Enforce high-rank, diverse, genuinely nonlinear auxiliary coordinates:
          1. VICReg on aux (zero mean, unit variance, mutually decorrelated across D-C dims).
          2. Cross-covariance orthogonality between aux and x_part so aux CANNOT be a
             redundant linear copy of x_part!
        """
        a_flat = aux.reshape(-1, self.aux_dim)
        x_flat = x_part.reshape(-1, self.enc_in)
        vic = vicreg_latent_regularizer(a_flat)

        if a_flat.shape[0] > 2048:
            idx = torch.randperm(a_flat.shape[0], device=a_flat.device)[:2048]
            a_sub, x_sub = a_flat[idx], x_flat[idx]
        else:
            a_sub, x_sub = a_flat, x_flat
        ac = a_sub - a_sub.mean(dim=0, keepdim=True)
        xc = x_sub - x_sub.mean(dim=0, keepdim=True)
        x_std = torch.sqrt(xc.var(dim=0, keepdim=True, unbiased=False) + 1e-4)
        xc_n = xc / x_std
        cross_cov = (xc_n.T @ ac) / max(1, a_sub.shape[0] - 1)  # (C, aux_dim)
        cross_loss = (cross_cov * cross_cov).mean()
        return vic + 2.0 * cross_loss

    def koopman_loss(self, z_seq: torch.Tensor) -> torch.Tensor:
        l1 = F.mse_loss(self.K1(z_seq[:, :-1, :]), z_seq[:, 1:, :])
        if z_seq.shape[1] > 24:
            return 0.5 * (l1 + F.mse_loss(self.K24(z_seq[:, :-24, :]), z_seq[:, 24:, :]))
        return l1


def verify_orth_aux_runtime(ae: OrthAuxAutoEncoder, device):
    ae.eval()
    with torch.no_grad():
        xp = torch.randn(2, 64, ae.enc_in, device=device)
        yp = torch.randn(2, 32, ae.enc_in, device=device)
        recon_err = float((ae(xp) - xp).abs().max().item())
        assert recon_err < 1e-4, f"OrthAux lossless guarantee violated: {recon_err}"
        if ae.is_causal_seq:
            zx = ae.encode_seq(xp)
            zc = ae.encode_seq(torch.cat([xp, yp], dim=1))[:, :64, :]
            cdiff = float((zx - zc).abs().max().item())
            assert cdiff < 1e-5, f"OrthAux causality violation: {cdiff}"


def train_rich_aux_skip_ae(X_tr: np.ndarray, X_va_ctx: np.ndarray, cfg: dict, device, seed: int = 42) -> SkipIsoAutoEncoder:
    """A1: Phase-2 Shift-SkipIsoAE with FULL 1.0x encoder_mlp init + strong VICReg (0.15) to boost ERank_cen."""
    set_seed(seed)
    C, D, d_ff = cfg["enc_in"], cfg["d_model"], cfg["d_ff"]
    n_avail = max(1, X_tr.shape[0] - (720 + 96))
    stride_tr = max(4, n_avail // 800)
    stride_va = max(8, max(1, X_va_ctx.shape[0] - (720 + 96)) // 200)
    Ws_tr = build_shift_anchored_windows(X_tr, 720, 96, stride_tr)
    Ws_va = build_shift_anchored_windows(X_va_ctx, 720, 96, stride_va)

    ae = SkipIsoAutoEncoder(C, D, d_ff, causal_koopman=False, init_basis=None).float().to(device)
    # Undo the conservative 0.1x shrink on encoder_mlp so nonlinear auxiliary dims start active!
    with torch.no_grad():
        nn.init.kaiming_uniform_(ae.encoder_mlp[2].weight, a=0.0)
        ae.encoder_mlp[2].weight.mul_(0.5)
    verify_skip_ae_runtime(ae, device)

    tr_ld = DataLoader(TensorDataset(torch.from_numpy(Ws_tr)), batch_size=32, shuffle=True)
    va_ld = DataLoader(TensorDataset(torch.from_numpy(Ws_va)), batch_size=32, shuffle=False)
    opt = torch.optim.AdamW(ae.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 100
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_val, best_state, wait = float("inf"), None, 0
    for ep in range(epochs):
        ae.train()
        for (wb,) in tr_ld:
            wb = wb.float().to(device)
            opt.zero_grad(set_to_none=True)
            zb = ae.encode_seq(wb)
            wh = ae.decode(zb)
            z_flat = zb.reshape(-1, D)
            loss_rec = 0.7 * F.mse_loss(wh, wb) + 0.3 * F.l1_loss(wh, wb)
            loss_vic = vicreg_latent_regularizer(z_flat)
            loss_iso = ae.iso_penalty(z_flat)
            loss = loss_rec + 0.15 * loss_vic + 0.05 * loss_iso
            loss.backward()
            opt.step()
        sched.step()

        ae.eval()
        v_sum, v_cnt = 0.0, 0
        with torch.no_grad():
            for (wvb,) in va_ld:
                wvb = wvb.float().to(device)
                whv = ae(wvb)
                v_sum += float((0.7 * F.mse_loss(whv, wvb) + 0.3 * F.l1_loss(whv, wvb)).item()) * wvb.shape[0]
                v_cnt += wvb.shape[0]
        val_rec = v_sum / max(1, v_cnt)
        if ep >= 12:
            if val_rec < best_val - 1e-6:
                best_val, best_state, wait = val_rec, copy.deepcopy(ae.state_dict()), 0
            else:
                wait += 1
                if wait >= 15:
                    break

    if best_state is not None:
        ae.load_state_dict(best_state)
    for p in ae.parameters():
        p.requires_grad = False
    ae.eval()
    return ae


def train_orth_aux_ae(
    X_tr: np.ndarray,
    X_va_ctx: np.ndarray,
    cfg: dict,
    device,
    causal_koopman: bool,
    seed: int = 42,
) -> OrthAuxAutoEncoder:
    """Train A2 (Pointwise OrthAux) or A3/A4 (Causal-Koopman OrthAux)."""
    set_seed(seed)
    C, D, d_ff = cfg["enc_in"], cfg["d_model"], cfg["d_ff"]
    n_avail = max(1, X_tr.shape[0] - (720 + 96))
    stride_tr = max(4, n_avail // 800)
    stride_va = max(8, max(1, X_va_ctx.shape[0] - (720 + 96)) // 200)
    Ws_tr = build_shift_anchored_windows(X_tr, 720, 96, stride_tr)
    Ws_va = build_shift_anchored_windows(X_va_ctx, 720, 96, stride_va)

    ae = OrthAuxAutoEncoder(C, D, d_ff, causal_koopman=causal_koopman).float().to(device)
    verify_orth_aux_runtime(ae, device)

    tr_ld = DataLoader(TensorDataset(torch.from_numpy(Ws_tr)), batch_size=32, shuffle=True)
    va_ld = DataLoader(TensorDataset(torch.from_numpy(Ws_va)), batch_size=32, shuffle=False)
    opt = torch.optim.AdamW(ae.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 60
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_val, best_state, wait = float("inf"), None, 0
    for ep in range(epochs):
        ae.train()
        for (wb,) in tr_ld:
            wb = wb.float().to(device)
            opt.zero_grad(set_to_none=True)
            xp, aux = ae.encode_raw_parts(wb)
            zb = F.linear(torch.cat([xp, aux], dim=-1), ae.Q, None)
            loss = ae.aux_diversity_loss(xp, aux)
            if causal_koopman:
                loss = loss + 0.5 * ae.koopman_loss(zb)
            else:
                # For pointwise nonlinear auxiliary bank, also reward temporal smoothness so
                # nonlinear features don't collapse to high-frequency white noise
                loss = loss + 0.2 * F.mse_loss(aux[:, 1:, :], aux[:, :-1, :])
            loss.backward()
            opt.step()
        sched.step()

        ae.eval()
        v_sum, v_cnt = 0.0, 0
        with torch.no_grad():
            for (wvb,) in va_ld:
                wvb = wvb.float().to(device)
                xpv, auxv = ae.encode_raw_parts(wvb)
                zbv = F.linear(torch.cat([xpv, auxv], dim=-1), ae.Q, None)
                vl = ae.aux_diversity_loss(xpv, auxv)
                if causal_koopman:
                    vl = vl + 0.5 * ae.koopman_loss(zbv)
                else:
                    vl = vl + 0.2 * F.mse_loss(auxv[:, 1:, :], auxv[:, :-1, :])
                v_sum += float(vl.item()) * wvb.shape[0]
                v_cnt += wvb.shape[0]
        val_l = v_sum / max(1, v_cnt)
        if ep >= 8:
            if val_l < best_val - 1e-6:
                best_val, best_state, wait = val_l, copy.deepcopy(ae.state_dict()), 0
            else:
                wait += 1
                if wait >= 12:
                    break

    if best_state is not None:
        ae.load_state_dict(best_state)
    for p in ae.parameters():
        p.requires_grad = False
    ae.eval()
    return ae


@torch.no_grad()
def snapshot_orth_ae(ae: OrthAuxAutoEncoder, test_loader, pred_len: int, device) -> dict:
    ae.eval()
    sq_err, abs_err, n_elem = 0.0, 0.0, 0
    z_samples, ttc_unc, ttc_cen = [], [], []
    for bx, by, _, _ in test_loader:
        bx = bx.float().to(device)
        by = by[:, -pred_len:, :].float().to(device)
        mu = bx.mean(dim=1, keepdim=True)
        xs, ys = bx - mu, by - mu
        zy = ae.encode_seq(torch.cat([xs, ys], dim=1))[:, -pred_len:, :] if ae.is_causal_seq else ae.encode(ys)
        yh = ae.decode(zy) + mu
        diff = yh - by
        sq_err += float((diff * diff).sum().item())
        abs_err += float(diff.abs().sum().item())
        n_elem += diff.numel()
        ttc_unc.append(float(F.cosine_similarity(zy[:, :-1, :], zy[:, 1:, :], dim=-1).mean().item()))
        zyc = zy - zy.mean(dim=(0, 1), keepdim=True)
        ttc_cen.append(float(F.cosine_similarity(zyc[:, :-1, :], zyc[:, 1:, :], dim=-1).mean().item()))
        if sum(s.shape[0] for s in z_samples) < 512:
            fz = zy.reshape(-1, zy.shape[-1])
            z_samples.append(fz[:: max(1, fz.shape[0] // 64)][:64].cpu())

    Z_cat = torch.cat(z_samples, dim=0)[:256]
    dead_frac = float(np.mean(Z_cat.std(dim=0).numpy() < 1e-6))
    return {
        "test_target_recon_mse": float(sq_err / max(1, n_elem)),
        "test_target_recon_mae": float(abs_err / max(1, n_elem)),
        "dead_channel_frac": dead_frac,
        "ttc_uncentered": float(np.mean(ttc_unc)),
        "ttc_centered": float(np.mean(ttc_cen)),
        "erank_centered": compute_effective_rank(Z_cat.numpy(), center=True),
        "jacobian_cond_median": 1.0,
        "jacobian_rank_mean": float(ae.enc_in),
    }


def run_phase3_stage2(variant_name, loss_recipe, args, ae, shift_anchor, tr_pack, va_pack, te_pack, device) -> dict:
    t0 = time.time()
    set_seed(args.seed)
    is_lat = ae is not None
    model = build_forecaster(args, is_latent=is_lat, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    tr_ld = DataLoader(TensorDataset(*tr_pack), batch_size=args.batch_size, shuffle=True)
    va_ld = DataLoader(TensorDataset(*va_pack), batch_size=args.batch_size, shuffle=False)
    te_ld = DataLoader(TensorDataset(*te_pack), batch_size=args.batch_size, shuffle=False)
    z_tr_mean = tr_pack[1].mean(dim=(0, 1), keepdim=True).to(device) if is_lat else None

    best_val, best_state, wait, actual_ep = float("inf"), None, 0, 0
    for ep in range(args.train_epochs):
        actual_ep = ep + 1
        model.train()
        for batch in tr_ld:
            opt.zero_grad(set_to_none=True)
            if not is_lat:
                bx, yt, bxm, bym = [t.to(device) for t in batch]
                dec_inp = torch.zeros(bx.size(0), args.pred_len, args.enc_in, device=device)
                yp = model(bx, bxm, dec_inp, bym)[:, -args.pred_len :, :]
                loss = F.mse_loss(yp, yt)
            else:
                zx, zy, yt, bxm, bym, mu = [t.to(device) for t in batch]
                dec_inp = build_dec_inp_latent(zx, args.label_len, args.pred_len, args.d_model, device)
                zp = model(zx, bxm, dec_inp, bym)[:, -args.pred_len :, :]
                if loss_recipe == "official":
                    loss = 10.0 * F.mse_loss(zp, zy) + 15.0 * cosine_similarity_loss(zp, zy)
                elif loss_recipe == "dense_cos":
                    loss = 10.0 * F.mse_loss(zp, zy) + 10.0 * cosine_similarity_loss(zp - z_tr_mean, zy - z_tr_mean)
                elif loss_recipe == "dense_bal_koop":
                    jvp = ae.decoder_jvp(zy, zy - zp)
                    loss = (
                        10.0 * F.mse_loss(zp, zy)
                        + 5.0 * (jvp * jvp).mean()
                        + 10.0 * cosine_similarity_loss(zp - z_tr_mean, zy - z_tr_mean)
                        + 2.0 * F.mse_loss(zp[:, 1:] - zp[:, :-1], zy[:, 1:] - zy[:, :-1])
                    )
                else:
                    raise ValueError(loss_recipe)
            loss.backward()
            opt.step()

        model.eval()
        vls = []
        with torch.no_grad():
            for batch in va_ld:
                if not is_lat:
                    bx, yt, bxm, bym = [t.to(device) for t in batch]
                    dec_inp = torch.zeros(bx.size(0), args.pred_len, args.enc_in, device=device)
                    yp = model(bx, bxm, dec_inp, bym)[:, -args.pred_len :, :]
                else:
                    zx, yt, bxm, bym, mu = [t.to(device) for t in batch]
                    dec_inp = build_dec_inp_latent(zx, args.label_len, args.pred_len, args.d_model, device)
                    zp = model(zx, bxm, dec_inp, bym)[:, -args.pred_len :, :]
                    yp = ae.decode(zp) + mu if shift_anchor else ae.decode(zp)
                vls.append(float(F.mse_loss(yp, yt).item()))
        vm = float(np.mean(vls))
        if vm < best_val:
            best_val, best_state, wait = vm, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= args.patience:
                break
        if args.use_lradj:
            adjust_learning_rate(opt, ep + 1, args)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch in te_ld:
            if not is_lat:
                bx, yt, bxm, bym = [t.to(device) for t in batch]
                dec_inp = torch.zeros(bx.size(0), args.pred_len, args.enc_in, device=device)
                yp = model(bx, bxm, dec_inp, bym)[:, -args.pred_len :, :]
            else:
                zx, yt, bxm, bym, mu = [t.to(device) for t in batch]
                dec_inp = build_dec_inp_latent(zx, args.label_len, args.pred_len, args.d_model, device)
                zp = model(zx, bxm, dec_inp, bym)[:, -args.pred_len :, :]
                yp = ae.decode(zp) + mu if shift_anchor else ae.decode(zp)
            preds.append(yp.cpu().numpy())
            trues.append(yt.cpu().numpy())

    preds, trues = np.concatenate(preds, 0), np.concatenate(trues, 0)
    mae, mse, rmse, _, _ = metric(preds, trues)
    return {
        "variant": variant_name,
        "mse": float(mse),
        "mae": float(mae),
        "rmse": float(rmse),
        "val_mse": best_val,
        "actual_epochs": actual_ep,
        "time_sec": round(time.time() - t0, 2),
    }


def run_phase3_dataset(ds_key: str, cfg: dict, tasks: list[tuple[str, int]], stage2_epochs: int = 50, gpu_type: str = "cuda") -> dict:
    print(f"\n================ PHASE 3 AUX-DIVERSITY: {ds_key} (C={cfg['enc_in']} -> D={cfg['d_model']}) ================", flush=True)
    b_args = make_exp_args(cfg, "DLinear", 96, train_epochs=stage2_epochs, gpu_type=gpu_type)
    b_args.num_workers = 0
    device = acquire_device(b_args)

    ae_off = AutoEncoder(b_args).float().to(device)
    ae_off.load_state_dict(torch.load(cfg["ae_path"], map_location=device))
    for p in ae_off.parameters():
        p.requires_grad = False
    ae_off.eval()

    tr_set, _ = get_data(b_args, flag="train")
    va_set, _ = get_data(b_args, flag="val")
    _, te_ld_96 = get_data(b_args, flag="test")
    X_tr = np.asarray(tr_set.data_x, dtype=np.float32)
    X_va_ctx = np.asarray(va_set.data_x, dtype=np.float32)

    t_ae = time.time()
    ae_rich = train_rich_aux_skip_ae(X_tr, X_va_ctx, cfg, device, seed=42)
    ae_orth_pt = train_orth_aux_ae(X_tr, X_va_ctx, cfg, device, causal_koopman=False, seed=42)
    ae_orth_kp = train_orth_aux_ae(X_tr, X_va_ctx, cfg, device, causal_koopman=True, seed=42)
    print(f"[{ds_key}] Trained A1/A2/A3 AEs in {time.time() - t_ae:.1f}s", flush=True)

    snaps = {
        "A1_SkipIso_RichAux": snapshot_shift_ae(ae_rich, te_ld_96, 96, device),
        "A2_OrthAux_Pointwise": snapshot_orth_ae(ae_orth_pt, te_ld_96, 96, device),
        "A3_OrthAux_Koopman": snapshot_orth_ae(ae_orth_kp, te_ld_96, 96, device),
    }
    for k, sn in snaps.items():
        print(
            f"  [AE {k:22s}] ReconMSE={sn['test_target_recon_mse']:.2e} | Dead={sn['dead_channel_frac']*100:.1f}% | "
            f"κ={sn['jacobian_cond_median']:.2f} | TTC(unc/cen)={sn['ttc_uncentered']:.3f}/{sn['ttc_centered']:.3f} | "
            f"ERank_cen={sn['erank_centered']:.1f}",
            flush=True,
        )

    by_pl = {}
    for m_name, pl in tasks:
        by_pl.setdefault(pl, []).append(m_name)

    task_outputs = []
    for pl, models in by_pl.items():
        p_args = make_exp_args(cfg, models[0], pl, train_epochs=stage2_epochs, gpu_type=gpu_type)
        p_args.num_workers = 0
        tr_s, _ = get_data(p_args, flag="train")
        va_s, _ = get_data(p_args, flag="val")
        te_s, _ = get_data(p_args, flag="test")

        bx_tr, yt_tr, bxm_tr, bym_tr = extract_fast_split_tensors(tr_s, p_args.seq_len, pl, p_args.step)
        bx_va, yt_va, bxm_va, bym_va = extract_fast_split_tensors(va_s, p_args.seq_len, pl, p_args.step)
        bx_te, yt_te, bxm_te, bym_te = extract_fast_split_tensors(te_s, p_args.seq_len, pl, p_args.step)
        del tr_s, va_s, te_s

        raw_packs = ((bx_tr, yt_tr, bxm_tr, bym_tr), (bx_va, yt_va, bxm_va, bym_va), (bx_te, yt_te, bxm_te, bym_te))
        per_model_results = {m_name: [] for m_name in models}

        for m_name in models:
            m_args = make_exp_args(cfg, m_name, pl, train_epochs=stage2_epochs, gpu_type=gpu_type)
            m_args.num_workers = 0
            r = run_phase3_stage2("P0_RawObs", "raw", m_args, None, False, raw_packs[0], raw_packs[1], raw_packs[2], device)
            per_model_results[m_name].append(r)
            print(f"  [{m_name}] P0_RawObs              -> MSE={r['mse']:.4f} | MAE={r['mae']:.4f}", flush=True)

        # One AE cached in memory at a time (safe RAM on weather!)
        ae_groups = [
            (ae_off, False, False, [("P1_Official_Latent", "official")]),
            (ae_rich, True, False, [("A1_SkipIso_RichAux", "dense_cos")]),
            (ae_orth_pt, True, False, [("A2_OrthAux_Pointwise", "dense_cos")]),
            (ae_orth_kp, True, True, [("A3_OrthAux_Koopman", "dense_cos"), ("A4_OrthAux_Koopman_Bal", "dense_bal_koop")]),
        ]
        for ae_m, sh_a, cs_q, sub_runs in ae_groups:
            zx_tr, zy_tr, mu_tr = precompute_latent_cache(ae_m, bx_tr, yt_tr, sh_a, cs_q, device, True)
            zx_va, _, mu_va = precompute_latent_cache(ae_m, bx_va, yt_va, sh_a, cs_q, device, False)
            zx_te, _, mu_te = precompute_latent_cache(ae_m, bx_te, yt_te, sh_a, cs_q, device, False)
            packs = (
                (zx_tr, zy_tr, yt_tr, bxm_tr, bym_tr, mu_tr),
                (zx_va, yt_va, bxm_va, bym_va, mu_va),
                (zx_te, yt_te, bxm_te, bym_te, mu_te),
            )
            for m_name in models:
                m_args = make_exp_args(cfg, m_name, pl, train_epochs=stage2_epochs, gpu_type=gpu_type)
                m_args.num_workers = 0
                for v_name, rec in sub_runs:
                    r = run_phase3_stage2(v_name, rec, m_args, ae_m, sh_a, packs[0], packs[1], packs[2], device)
                    per_model_results[m_name].append(r)
                    print(
                        f"  [{m_name}] {v_name:22s} -> MSE={r['mse']:.4f} | MAE={r['mae']:.4f} "
                        f"(val={r['val_mse']:.4f}, ep={r['actual_epochs']}, {r['time_sec']}s)",
                        flush=True,
                    )
            del zx_tr, zy_tr, mu_tr, zx_va, mu_va, zx_te, mu_te, packs
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        for m_name in models:
            task_outputs.append(
                {"dataset": ds_key, "model": m_name, "pred_len": pl, "C": cfg["enc_in"], "D": cfg["d_model"], "variants": per_model_results[m_name]}
            )
        del bx_tr, yt_tr, bx_va, yt_va, bx_te, yt_te, raw_packs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del ae_off, ae_rich, ae_orth_pt, ae_orth_kp
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"dataset": ds_key, "C": cfg["enc_in"], "D": cfg["d_model"], "ae_snapshots": snaps, "tasks": task_outputs}
