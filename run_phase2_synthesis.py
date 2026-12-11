"""
Phase 2 Synthesis: Unified Shift-Equivariant Skip-Isometric & Causal-Koopman
Representation Pipeline with Full-Rank Dense + Metric-Balanced Supervision.

Directly resolves all five representation-learning pathologies exposed in Phase 1:
  1. ReLU-Cone Collapse & Dead Bottleneck Channels -> Unconstrained GELU + VICReg.
  2. Severe OOD Level-Drift AE Collapse (51x ETTh2, 91x Exchange) WITHOUT
     Intermittent-Channel 1/std_X Explosion (Weather/Traffic) -> Exact Shift-Only
     Causal Window Anchoring (X - mu_X, Y - mu_X; decode D(Z_pred) + mu_X).
  3. Decoder Ill-Conditioning & Undercomplete Compression Floor (Traffic 862->512)
     -> Coupled Semi-Orthogonal / Top-D PCA Linear Skip + GELU Residual MLP +
     Spherical Conformal Isometry Regularizer.
  4. Rank-C Supervision Overfitting (Falsification of Sec 5.3.1) -> Full-Rank
     Dense Latent Supervision + Detached Jacobian-Metric + Zero-Mean Cosine Alignment.
  5. Non-Markovian Point-Wise Time-Blindness -> Strictly Causal Multi-Scale Delay
     Observables + Koopman Linear State Dynamics Prior.
"""

import copy
import gc
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from my_AE import AutoEncoder
from my_train import build_dec_inp_latent, build_dec_inp_original, cosine_similarity_loss
from my_utils import acquire_device, get_data, set_seed
from rep_learning_audit import compute_effective_rank
from rep_pipeline_models import (
    gelu_derivative,
    mlp_decoder_jvp,
    vicreg_latent_regularizer,
)
from run_rep_ablation import build_forecaster, make_exp_args
from utils.metrics import metric
from utils.tools import adjust_learning_rate


class SkipIsoAutoEncoder(nn.Module):
    """
    Semi-Orthogonal / PCA-Initialized Linear-Skip + 2-Layer GELU Residual AutoEncoder.
     Supports both point-wise (causal_koopman=False) and strictly causal delay-lifted
     Koopman state encoding (causal_koopman=True).
    """

    def __init__(self, enc_in: int, d_model: int, d_ff: int, causal_koopman: bool = False, init_basis: np.ndarray | None = None):
        super().__init__()
        self.enc_in = enc_in
        self.d_model = d_model
        self.d_ff = d_ff
        self.is_causal_seq = causal_koopman

        self.enc_skip = nn.Linear(enc_in, d_model, bias=False)
        self.dec_skip = nn.Linear(d_model, enc_in, bias=False)

        in_mlp_dim = 4 * enc_in if causal_koopman else enc_in
        self.encoder_mlp = nn.Sequential(
            nn.Linear(in_mlp_dim, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.decoder_mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, enc_in),
        )

        # Initialize linear skip as exact semi-orthogonal isometry (or top-D PCA basis when D < C)
        with torch.no_grad():
            if init_basis is not None:
                # init_basis: (D, C) with orthonormal rows
                B_t = torch.from_numpy(init_basis).float()
                self.enc_skip.weight.copy_(B_t)
                self.dec_skip.weight.copy_(B_t.T)
            else:
                m_dim = max(enc_in, d_model)
                Q = torch.empty(m_dim, m_dim)
                nn.init.orthogonal_(Q)
                P = Q[:d_model, :enc_in]  # (D, C)
                self.enc_skip.weight.copy_(P)
                self.dec_skip.weight.copy_(P.T)

            # Small residual init on output projections so epoch 0 starts near exact isometry
            self.encoder_mlp[2].weight.mul_(0.1)
            nn.init.zeros_(self.encoder_mlp[2].bias)
            self.decoder_mlp[2].weight.mul_(0.05)
            nn.init.zeros_(self.decoder_mlp[2].bias)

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

    def encode_seq(self, x: torch.Tensor) -> torch.Tensor:
        if not self.is_causal_seq:
            return self.enc_skip(x) + self.encoder_mlp(x)
        if x.ndim == 2:
            x3 = x.unsqueeze(0)
            out = self.enc_skip(x3) + self.encoder_mlp(self._causal_obs(x3))
            return out.squeeze(0)
        return self.enc_skip(x) + self.encoder_mlp(self._causal_obs(x))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode_seq(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec_skip(z) + self.decoder_mlp(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode_seq(x))

    def decoder_jvp(self, z: torch.Tensor, dz: torch.Tensor) -> torch.Tensor:
        """Exact detached Jacobian-vector product J_D(z) @ dz including linear skip."""
        return F.linear(dz, self.dec_skip.weight, None) + mlp_decoder_jvp(self.decoder_mlp, z, dz)

    def iso_penalty(self, z_flat: torch.Tensor, n_probes: int = 4) -> torch.Tensor:
        """Spherical fourth-moment conformal isometry penalty on full D(z) = dec_skip(z) + decoder_mlp(z)."""
        fc1, _, fc2 = self.decoder_mlp[0], self.decoder_mlp[1], self.decoder_mlp[2]
        W_skip = self.dec_skip.weight  # (C, D)
        D, C = self.d_model, self.enc_in

        z_sub = z_flat[torch.randperm(z_flat.shape[0], device=z_flat.device)[:512]] if z_flat.shape[0] > 512 else z_flat
        B = z_sub.shape[0]
        g_prime = gelu_derivative(F.linear(z_sub, fc1.weight, fc1.bias))

        q_list = []
        if D >= C:
            for _ in range(n_probes):
                v = torch.randn(B, C, device=z_sub.device, dtype=z_sub.dtype)
                v = v / torch.linalg.norm(v, dim=-1, keepdim=True).clamp_min(1e-12)
                u_mlp = F.linear(F.linear(v, fc2.weight.T, None) * g_prime, fc1.weight.T, None)
                u = F.linear(v, W_skip.T, None) + u_mlp
                q_list.append((u * u).sum(dim=-1))
        else:
            for _ in range(n_probes):
                r = torch.randn(B, D, device=z_sub.device, dtype=z_sub.dtype)
                r = r / torch.linalg.norm(r, dim=-1, keepdim=True).clamp_min(1e-12)
                w_mlp = F.linear(F.linear(r, fc1.weight, None) * g_prime, fc2.weight, None)
                w = F.linear(r, W_skip, None) + w_mlp
                q_list.append((w * w).sum(dim=-1))

        Q = torch.stack(q_list, dim=-1)
        q_mean = Q.mean(dim=-1, keepdim=True).detach().clamp_min(1e-6)
        return (((Q / q_mean) - 1.0) ** 2).mean() + F.relu(0.1 - Q.mean(dim=-1)).mean()

    def koopman_loss(self, z_seq: torch.Tensor) -> torch.Tensor:
        l1 = F.mse_loss(self.K1(z_seq[:, :-1, :]), z_seq[:, 1:, :])
        if z_seq.shape[1] > 24:
            return 0.5 * (l1 + F.mse_loss(self.K24(z_seq[:, :-24, :]), z_seq[:, 24:, :]))
        return l1


def verify_skip_ae_runtime(ae: SkipIsoAutoEncoder, device):
    """Verify exact JVP vs autograd and strict causality (zero future leakage)."""
    ae.eval()
    z = torch.randn(4, ae.d_model, device=device)
    dz = torch.randn(4, ae.d_model, device=device)
    jvp_ana = ae.decoder_jvp(z, dz)
    _, jvp_auto = torch.autograd.functional.jvp(lambda inp: ae.decode(inp), (z,), (dz,))
    err = float((jvp_ana - jvp_auto).abs().max().item())
    assert err < 1e-4, f"SkipIsoAutoEncoder JVP mismatch: {err}"

    if ae.is_causal_seq:
        with torch.no_grad():
            xp = torch.randn(2, 64, ae.enc_in, device=device)
            yp = torch.randn(2, 32, ae.enc_in, device=device)
            zx = ae.encode_seq(xp)
            zc = ae.encode_seq(torch.cat([xp, yp], dim=1))[:, :64, :]
            cdiff = float((zx - zc).abs().max().item())
        assert cdiff < 1e-5, f"Causality violation: {cdiff}"


def compute_pca_basis_if_undercomplete(X_tr_shifted_sample: np.ndarray, C: int, D: int) -> np.ndarray | None:
    if D >= C:
        return None
    Xc = X_tr_shifted_sample.astype(np.float64)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Vt[:D, :].astype(np.float32)  # (D, C)


def build_shift_anchored_windows(series_2d: np.ndarray, seq_len: int, horizon: int, stride: int) -> np.ndarray:
    """Slice windows (N, seq_len + horizon, C) and subtract causal lookback mean mu_X (NO std division!)."""
    t_tensor = torch.from_numpy(series_2d).float()  # (T, C)
    win_len = seq_len + horizon
    # unfold along time dim 0 -> (N, C, win_len) -> permute to (N, win_len, C)
    W = t_tensor.unfold(0, win_len, stride).permute(0, 2, 1).contiguous()
    mu_x = W[:, :seq_len, :].mean(dim=1, keepdim=True)
    return (W - mu_x).numpy()


def train_shift_skip_ae(
    X_tr: np.ndarray,
    X_va_ctx: np.ndarray,
    cfg: dict,
    device,
    causal_koopman: bool,
    seq_len: int = 720,
    horizon_ref: int = 96,
    seed: int = 42,
) -> SkipIsoAutoEncoder:
    set_seed(seed)
    C, D, d_ff = cfg["enc_in"], cfg["d_model"], cfg["d_ff"]

    n_avail = max(1, X_tr.shape[0] - (seq_len + horizon_ref))
    target_wins = 360 if C > 300 else 800
    stride_tr = max(4, n_avail // target_wins)
    stride_va = max(8, max(1, X_va_ctx.shape[0] - (seq_len + horizon_ref)) // 200)

    Ws_tr = build_shift_anchored_windows(X_tr, seq_len, horizon_ref, stride_tr)
    Ws_va = build_shift_anchored_windows(X_va_ctx, seq_len, horizon_ref, stride_va)

    pca_sample = Ws_tr[:, ::8, :].reshape(-1, C)[:8000]
    init_basis = compute_pca_basis_if_undercomplete(pca_sample, C, D)

    ae = SkipIsoAutoEncoder(C, D, d_ff, causal_koopman=causal_koopman, init_basis=init_basis).float().to(device)
    verify_skip_ae_runtime(ae, device)

    bs = 16 if C > 300 else 32
    lr = 5e-4 if C > 300 else 1e-3
    epochs = 80 if C > 300 else 100
    patience = 15
    warmup = 10

    tr_ld = DataLoader(TensorDataset(torch.from_numpy(Ws_tr)), batch_size=bs, shuffle=True)
    va_ld = DataLoader(TensorDataset(torch.from_numpy(Ws_va)), batch_size=bs, shuffle=False)

    opt = torch.optim.AdamW(ae.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_val = float("inf")
    best_state = None
    wait = 0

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
            loss = loss_rec + 0.02 * loss_vic + 0.02 * loss_iso
            if causal_koopman:
                loss = loss + 0.02 * ae.koopman_loss(zb)
            loss.backward()
            opt.step()
        sched.step()

        ae.eval()
        v_sum, v_cnt = 0.0, 0
        with torch.no_grad():
            for (wvb,) in va_ld:
                wvb = wvb.float().to(device)
                whv = ae(wvb)
                v_rec = 0.7 * F.mse_loss(whv, wvb) + 0.3 * F.l1_loss(whv, wvb)
                v_sum += float(v_rec.item()) * wvb.shape[0]
                v_cnt += wvb.shape[0]
        val_rec = v_sum / max(1, v_cnt)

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
def snapshot_shift_ae(ae: SkipIsoAutoEncoder, test_loader, pred_len: int, device) -> dict:
    ae.eval()
    sq_err, abs_err, n_elem = 0.0, 0.0, 0
    z_samples = []
    ttc_unc, ttc_cen = [], []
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

    Z_cat = torch.cat(z_samples, dim=0)[:256].to(device)
    dead_frac = float(np.mean(Z_cat.std(dim=0).cpu().numpy() < 1e-6))

    fc1, _, fc2 = ae.decoder_mlp[0], ae.decoder_mlp[1], ae.decoder_mlp[2]
    gp = gelu_derivative(F.linear(Z_cat, fc1.weight, fc1.bias))
    J = ae.dec_skip.weight.unsqueeze(0) + torch.einsum("cf,mf,fd->mcd", fc2.weight, gp, fc1.weight)
    _, S, _ = torch.linalg.svd(J, full_matrices=False)
    tol = S[:, :1] * max(J.shape[1], J.shape[2]) * 1e-6
    act = S > tol
    s_min = torch.where(act, S, torch.full_like(S, float("inf"))).min(dim=-1).values
    val = torch.isfinite(s_min) & (s_min > 1e-12)
    conds = (S[val, 0] / s_min[val]).cpu().numpy()

    return {
        "test_target_recon_mse": float(sq_err / max(1, n_elem)),
        "test_target_recon_mae": float(abs_err / max(1, n_elem)),
        "dead_channel_frac": dead_frac,
        "ttc_uncentered": float(np.mean(ttc_unc)),
        "ttc_centered": float(np.mean(ttc_cen)),
        "erank_centered": compute_effective_rank(Z_cat.cpu().numpy(), center=True),
        "jacobian_cond_median": float(np.median(conds)) if len(conds) else None,
        "jacobian_rank_mean": float(act.sum(dim=-1).float().mean().item()),
    }


def extract_fast_split_tensors(dataset_obj, seq_len: int, pred_len: int, step: int):
    """Vectorized zero-IPC sliding-window extraction using torch.Tensor.unfold."""
    dx = torch.from_numpy(np.asarray(dataset_obj.data_x, dtype=np.float32))
    ds = torch.from_numpy(np.asarray(dataset_obj.data_stamp, dtype=np.float32))
    win = seq_len + pred_len
    W_x = dx.unfold(0, win, step).permute(0, 2, 1).contiguous()
    W_s = ds.unfold(0, win, step).permute(0, 2, 1).contiguous()
    bx = W_x[:, :seq_len, :]
    yt = W_x[:, seq_len:, :]
    bxm = W_s[:, :seq_len, :]
    bym = W_s[:, seq_len:, :]
    return bx, yt, bxm, bym


@torch.no_grad()
def precompute_latent_cache(ae, bx_all, yt_all, shift_anchor: bool, causal_seq: bool, device, include_zy: bool, bs: int = 512):
    zxs, zys, mus = [], [], []
    for s in range(0, bx_all.shape[0], bs):
        bx = bx_all[s : s + bs].to(device)
        if shift_anchor:
            mu = bx.mean(dim=1, keepdim=True)
            xin = bx - mu
        else:
            mu = torch.zeros(bx.size(0), 1, bx.size(2), device=device)
            xin = bx
        zx = ae.encode_seq(xin) if causal_seq else ae.encode(xin)
        zxs.append(zx.cpu())
        mus.append(mu.cpu())
        if include_zy:
            yt = yt_all[s : s + bs].to(device)
            yin = (yt - mu) if shift_anchor else yt
            zy = ae.encode_seq(torch.cat([xin, yin], dim=1))[:, -yt.size(1) :, :] if causal_seq else ae.encode(yin)
            zys.append(zy.cpu())
    return (torch.cat(zxs, 0), torch.cat(zys, 0) if include_zy else None, torch.cat(mus, 0))


def run_cached_stage2(
    variant_name: str,
    loss_recipe: str,
    args,
    ae,
    shift_anchor: bool,
    causal_seq: bool,
    tr_pack,
    va_pack,
    te_pack,
    device,
) -> dict:
    """
    Fast pre-cached Stage-2 training on GPU/CPU with zero DataLoader IPC overhead.
    loss_recipe in {'raw_obs', 'raw_shift', 'official', 'dense_mse', 'dense_bal_cos', 'dense_bal_koop'}.
    """
    t0 = time.time()
    set_seed(args.seed)
    is_lat = ae is not None
    model = build_forecaster(args, is_latent=is_lat, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    tr_ld = DataLoader(TensorDataset(*tr_pack), batch_size=args.batch_size, shuffle=True)
    va_ld = DataLoader(TensorDataset(*va_pack), batch_size=args.batch_size, shuffle=False)
    te_ld = DataLoader(TensorDataset(*te_pack), batch_size=args.batch_size, shuffle=False)

    # Precompute train-split latent mean for zero-cone centered cosine alignment
    if is_lat:
        z_tr_mean = tr_pack[1].mean(dim=(0, 1), keepdim=True).to(device)
    else:
        z_tr_mean = None

    best_val, best_state, wait, actual_ep = float("inf"), None, 0, 0
    accum = args.accum_steps
    n_steps = len(tr_ld)

    for ep in range(args.train_epochs):
        actual_ep = ep + 1
        model.train()
        for i, batch in enumerate(tr_ld):
            if i % accum == 0:
                opt.zero_grad(set_to_none=True)

            if not is_lat:
                bx, yt, bxm, bym = [t.to(device) for t in batch]
                if shift_anchor:
                    mu = bx.mean(dim=1, keepdim=True)
                    dec_inp = torch.zeros(bx.size(0), args.pred_len, args.enc_in, device=device)
                    yp = model(bx - mu, bxm, dec_inp, bym)[:, -args.pred_len :, :] + mu
                else:
                    dec_inp = torch.zeros(bx.size(0), args.pred_len, args.enc_in, device=device)
                    yp = model(bx, bxm, dec_inp, bym)[:, -args.pred_len :, :]
                loss = F.mse_loss(yp, yt)
            else:
                zx, zy, yt, bxm, bym, mu = [t.to(device) for t in batch]
                dec_inp = build_dec_inp_latent(zx, args.label_len, args.pred_len, args.d_model, device)
                zp = model(zx, bxm, dec_inp, bym)[:, -args.pred_len :, :]

                if loss_recipe == "official":
                    loss = 10.0 * F.mse_loss(zp, zy) + 15.0 * cosine_similarity_loss(zp, zy)
                elif loss_recipe == "dense_mse":
                    loss = 10.0 * F.mse_loss(zp, zy)
                elif loss_recipe in ("dense_bal_cos", "dense_bal_koop"):
                    # Full-rank D-dim supervision + exact readout JVP metric + centered directional cosine
                    jvp = ae.decoder_jvp(zy, zy - zp) if hasattr(ae, "decoder_jvp") else mlp_decoder_jvp(ae.decoder, zy, zy - zp)
                    loss_dense = F.mse_loss(zp, zy)
                    loss_jac = (jvp * jvp).mean()
                    loss_ccos = cosine_similarity_loss(zp - z_tr_mean, zy - z_tr_mean)
                    loss = 10.0 * loss_dense + 10.0 * loss_jac + 5.0 * loss_ccos
                    if loss_recipe == "dense_bal_koop":
                        loss = loss + 2.0 * F.mse_loss(zp[:, 1:] - zp[:, :-1], zy[:, 1:] - zy[:, :-1])
                else:
                    raise ValueError(f"Unknown recipe: {loss_recipe}")

            wsz = min(accum, n_steps - (i // accum) * accum)
            (loss / wsz).backward()
            if (i + 1) % accum == 0:
                opt.step()
        if n_steps % accum != 0:
            opt.step()

        # Validation MSE in observation space
        model.eval()
        vls = []
        with torch.no_grad():
            for batch in va_ld:
                if not is_lat:
                    bx, yt, bxm, bym = [t.to(device) for t in batch]
                    if shift_anchor:
                        mu = bx.mean(dim=1, keepdim=True)
                        dec_inp = torch.zeros(bx.size(0), args.pred_len, args.enc_in, device=device)
                        yp = model(bx - mu, bxm, dec_inp, bym)[:, -args.pred_len :, :] + mu
                    else:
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
                if shift_anchor:
                    mu = bx.mean(dim=1, keepdim=True)
                    dec_inp = torch.zeros(bx.size(0), args.pred_len, args.enc_in, device=device)
                    yp = model(bx - mu, bxm, dec_inp, bym)[:, -args.pred_len :, :] + mu
                else:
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


def run_phase2_dataset(ds_key: str, cfg: dict, tasks: list[tuple[str, int]], stage2_epochs: int = 50, gpu_type: str = "cuda") -> dict:
    print(f"\n================ PHASE 2 SYNTHESIS: {ds_key} (C={cfg['enc_in']} -> D={cfg['d_model']}) ================", flush=True)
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
    ae_skip_iso = train_shift_skip_ae(X_tr, X_va_ctx, cfg, device, causal_koopman=False, seed=42)
    ae_skip_koop = train_shift_skip_ae(X_tr, X_va_ctx, cfg, device, causal_koopman=True, seed=42)
    print(f"[{ds_key}] Trained Shift-SkipIsoAE & Shift-SkipKoopmanAE in {time.time() - t_ae:.1f}s", flush=True)

    snaps = {
        "S_ShiftSkipIsoAE": snapshot_shift_ae(ae_skip_iso, te_ld_96, 96, device),
        "S_ShiftSkipKoopmanAE": snapshot_shift_ae(ae_skip_koop, te_ld_96, 96, device),
    }
    for k, sn in snaps.items():
        print(
            f"  [AE {k:22s}] ReconMSE={sn['test_target_recon_mse']:.6f} | Dead={sn['dead_channel_frac']*100:.1f}% | "
            f"κ_med={sn['jacobian_cond_median']:.2f} | TTC(unc/cen)={sn['ttc_uncentered']:.3f}/{sn['ttc_centered']:.3f} | "
            f"ERank={sn['erank_centered']:.1f}",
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

        # Accumulate per-model variant results while caching ONLY ONE AE at a time (3x lower host RAM)
        per_model_results = {m_name: [] for m_name in models}

        # 1. Raw observation baselines (P0_RawObs, P0_RawObs_Shift)
        for m_name in models:
            print(f"\n--- {ds_key} | {m_name} | H={pl} (Raw baselines) ---", flush=True)
            m_args = make_exp_args(cfg, m_name, pl, train_epochs=stage2_epochs, gpu_type=gpu_type)
            m_args.num_workers = 0
            for v_name, rec, sh_a in [("P0_RawObs", "raw_obs", False), ("P0_RawObs_Shift", "raw_shift", True)]:
                r = run_cached_stage2(v_name, rec, m_args, None, sh_a, False, raw_packs[0], raw_packs[1], raw_packs[2], device)
                per_model_results[m_name].append(r)
                print(
                    f"  {v_name:30s} -> Test MSE={r['mse']:.4f} | MAE={r['mae']:.4f} "
                    f"(val={r['val_mse']:.4f}, ep={r['actual_epochs']}, {r['time_sec']}s)",
                    flush=True,
                )

        # 2. Latent variants: materialize, evaluate, and immediately free ONE AE cache at a time
        ae_groups = [
            (ae_off, False, False, [("P1_Official_Latent", "official")]),
            (ae_skip_iso, True, False, [("S1_ShiftSkipIso_DenseMSE", "dense_mse"), ("S2_ShiftSkipIso_DenseBal", "dense_bal_cos")]),
            (ae_skip_koop, True, True, [("S3_ShiftSkipKoopman_DenseBal", "dense_bal_koop")]),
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
                    r = run_cached_stage2(v_name, rec, m_args, ae_m, sh_a, cs_q, packs[0], packs[1], packs[2], device)
                    per_model_results[m_name].append(r)
                    print(
                        f"  [{m_name}] {v_name:30s} -> Test MSE={r['mse']:.4f} | MAE={r['mae']:.4f} "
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

    return {"dataset": ds_key, "C": cfg["enc_in"], "D": cfg["d_model"], "ae_snapshots": snaps, "tasks": task_outputs}
