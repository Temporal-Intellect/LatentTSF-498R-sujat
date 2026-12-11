"""
Phase 4: Energy-Calibrated Unified Latent Representation Pipeline (UniLatentAE).

Unifies Overcomplete Lossless Orthogonal Lifting (D >= C, Phase 3) and
Undercomplete Top-D PCA Linear-Skip Isometric Compression (D < C, Phase 2)
into ONE single architecture and ONE Stage-2 recipe across all 5 datasets / 9 tasks:

    z_t = W_skip @ x_tilde_t + U_perp @ a_tilde_psi(phi_t)
    x_tilde_hat_t = W_skip^T @ z_t + r_theta(z_t)

where x_tilde_t = x_t - mu_X is strictly causally shift-anchored:
  - When D >= C (overcomplete):
      Q = [W_skip, U_perp] in O(D), r_theta == 0 identically
      -> Exact lossless reconstruction (Recon MSE ~ 1e-13), exact kappa(J_D) == 1.000.
      -> Smooth LayerNorm-free causal Koopman auxiliary features a_psi(phi_t) regularized
         by VICReg + cross-covariance orthogonality + scale-invariant Koopman dynamics.
      -> Frozen training-set energy calibration:
             a_tilde_t = gamma * sigma_sig * sqrt(C / (D - C)) * (a_psi(phi_t) / rms_aux)
         guaranteeing exact signal-to-auxiliary energy ratio 1 : gamma^2 regardless of
         C, D, or local volatility sigma_sig (fixing Phase 3's LayerNorm imbalance on
         Exchange and Weather!).
  - When D < C (undercomplete, e.g. Traffic 862 -> 512):
      dim(ker(W_skip^T)) == 0 -> U_perp vanishes automatically; W_skip is initialized
      to top-D training PCA singular vectors and r_theta recovers the truncated tail
      under VICReg + spherical conformal isometry.
"""

import copy
import gc
import math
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
from rep_pipeline_models import gelu_derivative, mlp_decoder_jvp, vicreg_latent_regularizer
from run_phase2_synthesis import (
    build_shift_anchored_windows,
    compute_pca_basis_if_undercomplete,
    extract_fast_split_tensors,
    precompute_latent_cache,
)
from run_rep_ablation import build_forecaster, make_exp_args
from utils.metrics import metric
from utils.tools import adjust_learning_rate


class UniLatentAutoEncoder(nn.Module):
    """
    Unified Shift-Equivariant State AutoEncoder handling BOTH D >= C (lossless
    energy-calibrated orthogonal Koopman lifting) and D < C (top-D PCA linear-skip
    isometric compression) under one geometric equation.
    """

    def __init__(
        self,
        enc_in: int,
        d_model: int,
        d_ff: int,
        gamma: float = 1.0,
        sig_rms: float = 1.0,
        init_basis: np.ndarray | None = None,
    ):
        super().__init__()
        self.enc_in = enc_in
        self.d_model = d_model
        self.d_ff = d_ff
        self.gamma = float(gamma)
        self.is_overcomplete = d_model >= enc_in
        self.aux_dim = max(0, d_model - enc_in)
        self.is_causal_seq = self.is_overcomplete and (self.aux_dim > 0)

        if self.is_overcomplete:
            Q = torch.empty(d_model, d_model)
            nn.init.orthogonal_(Q)
            self.register_buffer("Q", Q)
            self.register_buffer("sig_rms", torch.tensor(float(max(sig_rms, 1e-4)), dtype=torch.float32))
            if self.aux_dim > 0:
                init_scale = self.gamma * float(max(sig_rms, 1e-4)) * math.sqrt(enc_in / self.aux_dim)
                self.register_buffer("aux_scale", torch.tensor(init_scale, dtype=torch.float32))
                # Smooth, LayerNorm-free causal auxiliary bank: avoids per-timestep division
                # blowups on calm/quiet windows (Exchange, Weather) while VICReg + frozen
                # training-set RMS calibration guarantees exact energy ratio 1 : gamma^2.
                self.aux_net = nn.Sequential(
                    nn.Linear(4 * enc_in, d_ff),
                    nn.GELU(),
                    nn.Linear(d_ff, d_ff),
                    nn.GELU(),
                    nn.Linear(d_ff, self.aux_dim),
                )
                self.K1 = nn.Linear(d_model, d_model, bias=False)
                self.K24 = nn.Linear(d_model, d_model, bias=False)
                nn.init.eye_(self.K1.weight)
                nn.init.eye_(self.K24.weight)
            else:
                self.register_buffer("aux_scale", torch.tensor(0.0, dtype=torch.float32))
        else:
            # Undercomplete compression branch (D < C): top-D PCA linear skip + GELU residual
            self.enc_skip = nn.Linear(enc_in, d_model, bias=False)
            self.dec_skip = nn.Linear(d_model, enc_in, bias=False)
            self.encoder_mlp = nn.Sequential(
                nn.Linear(enc_in, d_ff),
                nn.GELU(),
                nn.Linear(d_ff, d_model),
            )
            self.decoder_mlp = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Linear(d_ff, enc_in),
            )
            with torch.no_grad():
                if init_basis is not None:
                    B_t = torch.from_numpy(init_basis).float()
                    self.enc_skip.weight.copy_(B_t)
                    self.dec_skip.weight.copy_(B_t.T)
                else:
                    Q = torch.empty(enc_in, enc_in)
                    nn.init.orthogonal_(Q)
                    P = Q[:d_model, :enc_in]
                    self.enc_skip.weight.copy_(P)
                    self.dec_skip.weight.copy_(P.T)
                self.encoder_mlp[2].weight.mul_(0.1)
                nn.init.zeros_(self.encoder_mlp[2].bias)
                self.decoder_mlp[2].weight.mul_(0.05)
                nn.init.zeros_(self.decoder_mlp[2].bias)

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

    def encode_raw_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (x_part, unscaled_aux) for overcomplete Stage-1 training."""
        squeezed = x.ndim == 2
        x3 = x.unsqueeze(0) if squeezed else x
        aux_raw = self.aux_net(self._causal_obs(x3))
        if squeezed:
            aux_raw = aux_raw.squeeze(0)
        return x, aux_raw

    def encode_seq(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_overcomplete:
            if self.aux_dim == 0:
                return F.linear(x, self.Q, None)
            x_part, aux_raw = self.encode_raw_aux(x)
            aux_scaled = self.aux_scale * aux_raw
            concat = torch.cat([x_part, aux_scaled], dim=-1)
            return F.linear(concat, self.Q, None)
        return self.enc_skip(x) + self.encoder_mlp(x)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode_seq(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if self.is_overcomplete:
            unrot = F.linear(z, self.Q.T, None)
            return unrot[..., : self.enc_in]
        return self.dec_skip(z) + self.decoder_mlp(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode_seq(x))

    def decoder_jvp(self, z: torch.Tensor, dz: torch.Tensor) -> torch.Tensor:
        if self.is_overcomplete:
            return self.decode(dz)
        return F.linear(dz, self.dec_skip.weight, None) + mlp_decoder_jvp(self.decoder_mlp, z, dz)

    def aux_diversity_loss(self, x_part: torch.Tensor, aux_raw: torch.Tensor) -> torch.Tensor:
        """VICReg on raw aux (unit variance, zero mean, decorrelated) + cross-cov orthogonality to x."""
        a_flat = aux_raw.reshape(-1, self.aux_dim)
        x_flat = x_part.reshape(-1, self.enc_in)
        vic = vicreg_latent_regularizer(a_flat)

        if a_flat.shape[0] > 2048:
            idx = torch.randperm(a_flat.shape[0], device=a_flat.device)[:2048]
            a_sub, x_sub = a_flat[idx], x_flat[idx]
        else:
            a_sub, x_sub = a_flat, x_flat
        ac = a_sub - a_sub.mean(dim=0, keepdim=True)
        a_std = torch.sqrt(ac.var(dim=0, keepdim=True, unbiased=False) + 1e-4)
        ac_n = ac / a_std
        xc = x_sub - x_sub.mean(dim=0, keepdim=True)
        x_std = torch.sqrt(xc.var(dim=0, keepdim=True, unbiased=False) + 1e-4)
        xc_n = xc / x_std
        cross_cov = (xc_n.T @ ac_n) / max(1, a_sub.shape[0] - 1)
        cross_loss = (cross_cov * cross_cov).mean()
        return vic + 2.0 * cross_loss

    def koopman_loss(self, z_seq: torch.Tensor) -> torch.Tensor:
        """Scale-invariant multi-step Koopman linear predictability loss."""
        scale = (z_seq * z_seq).mean().detach().clamp_min(1e-6)
        l1 = F.mse_loss(self.K1(z_seq[:, :-1, :]), z_seq[:, 1:, :]) / scale
        if z_seq.shape[1] > 24:
            l24 = F.mse_loss(self.K24(z_seq[:, :-24, :]), z_seq[:, 24:, :]) / scale
            return 0.5 * (l1 + l24)
        return l1

    def iso_penalty(self, z_flat: torch.Tensor, n_probes: int = 4) -> torch.Tensor:
        """Spherical fourth-moment conformal isometry penalty for undercomplete branch (D < C)."""
        fc1, _, fc2 = self.decoder_mlp[0], self.decoder_mlp[1], self.decoder_mlp[2]
        W_skip = self.dec_skip.weight
        D = self.d_model

        z_sub = z_flat[torch.randperm(z_flat.shape[0], device=z_flat.device)[:512]] if z_flat.shape[0] > 512 else z_flat
        B = z_sub.shape[0]
        g_prime = gelu_derivative(F.linear(z_sub, fc1.weight, fc1.bias))

        q_list = []
        for _ in range(n_probes):
            r = torch.randn(B, D, device=z_sub.device, dtype=z_sub.dtype)
            r = r / torch.linalg.norm(r, dim=-1, keepdim=True).clamp_min(1e-12)
            w_mlp = F.linear(F.linear(r, fc1.weight, None) * g_prime, fc2.weight, None)
            w = F.linear(r, W_skip, None) + w_mlp
            q_list.append((w * w).sum(dim=-1))

        Q = torch.stack(q_list, dim=-1)
        q_mean = Q.mean(dim=-1, keepdim=True).detach().clamp_min(1e-6)
        return (((Q / q_mean) - 1.0) ** 2).mean() + F.relu(0.1 - Q.mean(dim=-1)).mean()

    @torch.no_grad()
    def calibrate_aux_energy(self, Ws_tr: np.ndarray, device) -> float:
        """Freeze exact training-set aux_scale so E_train[||a_tilde||^2] / E_train[||x_tilde||^2] == gamma^2."""
        if not self.is_overcomplete or self.aux_dim == 0:
            return 0.0
        self.eval()
        ld = DataLoader(TensorDataset(torch.from_numpy(Ws_tr)), batch_size=32, shuffle=False)
        sig_sq, aux_sq, n_steps = 0.0, 0.0, 0
        for (wb,) in ld:
            wb = wb.float().to(device)
            xp, aux_raw = self.encode_raw_aux(wb)
            sig_sq += float((xp * xp).sum().item())
            aux_sq += float((aux_raw * aux_raw).sum().item())
            n_steps += xp.shape[0] * xp.shape[1]
        sig_e = sig_sq / max(1, n_steps)
        aux_e = aux_sq / max(1, n_steps)
        exact_scale = self.gamma * math.sqrt(max(sig_e, 1e-8) / max(aux_e, 1e-8))
        self.aux_scale.fill_(exact_scale)
        return exact_scale


def verify_unilatent_runtime(ae: UniLatentAutoEncoder, device):
    ae.eval()
    if ae.is_overcomplete:
        with torch.no_grad():
            xp = torch.randn(2, 64, ae.enc_in, device=device)
            yp = torch.randn(2, 32, ae.enc_in, device=device)
            recon_err = float((ae(xp) - xp).abs().max().item())
            assert recon_err < 1e-4, f"UniLatent lossless violation: {recon_err}"
            if ae.is_causal_seq:
                zx = ae.encode_seq(xp)
                zc = ae.encode_seq(torch.cat([xp, yp], dim=1))[:, :64, :]
                cdiff = float((zx - zc).abs().max().item())
                assert cdiff < 1e-5, f"UniLatent causality violation: {cdiff}"
    else:
        z = torch.randn(4, ae.d_model, device=device)
        dz = torch.randn(4, ae.d_model, device=device)
        jvp_ana = ae.decoder_jvp(z, dz)
        _, jvp_auto = torch.autograd.functional.jvp(lambda inp: ae.decode(inp), (z,), (dz,))
        err = float((jvp_ana - jvp_auto).abs().max().item())
        assert err < 1e-4, f"UniLatent undercomplete JVP mismatch: {err}"


def train_unilatent_ae(
    X_tr: np.ndarray,
    X_va_ctx: np.ndarray,
    cfg: dict,
    device,
    gamma: float = 1.0,
    seq_len: int = 720,
    horizon_ref: int = 96,
    seed: int = 42,
) -> UniLatentAutoEncoder:
    """Unified Stage-1 training for UniLatentAutoEncoder (handles both D >= C and D < C)."""
    set_seed(seed)
    C, D, d_ff = cfg["enc_in"], cfg["d_model"], cfg["d_ff"]

    n_avail = max(1, X_tr.shape[0] - (seq_len + horizon_ref))
    target_wins = 360 if C > 300 else 800
    stride_tr = max(4, n_avail // target_wins)
    stride_va = max(8, max(1, X_va_ctx.shape[0] - (seq_len + horizon_ref)) // 200)

    Ws_tr = build_shift_anchored_windows(X_tr, seq_len, horizon_ref, stride_tr)
    Ws_va = build_shift_anchored_windows(X_va_ctx, seq_len, horizon_ref, stride_va)

    sig_rms = float(np.sqrt(np.mean(Ws_tr.astype(np.float64) ** 2)))
    pca_sample = Ws_tr[:, ::8, :].reshape(-1, C)[:8000]
    init_basis = compute_pca_basis_if_undercomplete(pca_sample, C, D)

    ae = UniLatentAutoEncoder(
        C, D, d_ff, gamma=gamma, sig_rms=sig_rms, init_basis=init_basis
    ).float().to(device)
    verify_unilatent_runtime(ae, device)

    if ae.is_overcomplete and ae.aux_dim > 0:
        tr_ld = DataLoader(TensorDataset(torch.from_numpy(Ws_tr)), batch_size=32, shuffle=True)
        va_ld = DataLoader(TensorDataset(torch.from_numpy(Ws_va)), batch_size=32, shuffle=False)
        opt = torch.optim.AdamW(ae.parameters(), lr=1e-3, weight_decay=1e-4)
        epochs, warmup, patience = 60, 8, 12
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        best_val, best_state, wait = float("inf"), None, 0
        for ep in range(epochs):
            ae.train()
            for (wb,) in tr_ld:
                wb = wb.float().to(device)
                opt.zero_grad(set_to_none=True)
                xp, aux_raw = ae.encode_raw_aux(wb)
                zb = F.linear(torch.cat([xp, ae.aux_scale * aux_raw], dim=-1), ae.Q, None)
                loss = ae.aux_diversity_loss(xp, aux_raw) + 0.5 * ae.koopman_loss(zb)
                loss.backward()
                opt.step()
            sched.step()

            ae.eval()
            v_sum, v_cnt = 0.0, 0
            with torch.no_grad():
                for (wvb,) in va_ld:
                    wvb = wvb.float().to(device)
                    xpv, auxv = ae.encode_raw_aux(wvb)
                    zbv = F.linear(torch.cat([xpv, ae.aux_scale * auxv], dim=-1), ae.Q, None)
                    vl = ae.aux_diversity_loss(xpv, auxv) + 0.5 * ae.koopman_loss(zbv)
                    v_sum += float(vl.item()) * wvb.shape[0]
                    v_cnt += wvb.shape[0]
            val_l = v_sum / max(1, v_cnt)
            if ep >= warmup:
                if val_l < best_val - 1e-6:
                    best_val, best_state, wait = val_l, copy.deepcopy(ae.state_dict()), 0
                else:
                    wait += 1
                    if wait >= patience:
                        break
        if best_state is not None:
            ae.load_state_dict(best_state)
        # Lock exact training-set signal-to-auxiliary energy ratio == 1 : gamma^2
        ae.calibrate_aux_energy(Ws_tr, device)

    elif not ae.is_overcomplete:
        bs = 16 if C > 300 else 32
        lr = 5e-4 if C > 300 else 1e-3
        epochs, warmup, patience = (80 if C > 300 else 100), 10, 15
        tr_ld = DataLoader(TensorDataset(torch.from_numpy(Ws_tr)), batch_size=bs, shuffle=True)
        va_ld = DataLoader(TensorDataset(torch.from_numpy(Ws_va)), batch_size=bs, shuffle=False)
        opt = torch.optim.AdamW(ae.parameters(), lr=lr, weight_decay=1e-4)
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
                loss = loss_rec + 0.02 * loss_vic + 0.02 * loss_iso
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
                    best_val, best_state, wait = val_rec, copy.deepcopy(ae.state_dict()), 0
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
def snapshot_unilatent_ae(ae: UniLatentAutoEncoder, test_loader, pred_len: int, device) -> dict:
    ae.eval()
    sq_err, abs_err, n_elem = 0.0, 0.0, 0
    sig_e_sum, aux_e_sum = 0.0, 0.0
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
        if ae.is_overcomplete and ae.aux_dim > 0:
            unrot = F.linear(zy, ae.Q.T, None)
            sig_p = unrot[..., : ae.enc_in]
            aux_p = unrot[..., ae.enc_in :]
            sig_e_sum += float((sig_p * sig_p).sum().item())
            aux_e_sum += float((aux_p * aux_p).sum().item())
        ttc_unc.append(float(F.cosine_similarity(zy[:, :-1, :], zy[:, 1:, :], dim=-1).mean().item()))
        zyc = zy - zy.mean(dim=(0, 1), keepdim=True)
        ttc_cen.append(float(F.cosine_similarity(zyc[:, :-1, :], zyc[:, 1:, :], dim=-1).mean().item()))
        if sum(s.shape[0] for s in z_samples) < 512:
            fz = zy.reshape(-1, zy.shape[-1])
            z_samples.append(fz[:: max(1, fz.shape[0] // 64)][:64].cpu())

    Z_cat = torch.cat(z_samples, dim=0)[:256]
    dead_frac = float(np.mean(Z_cat.std(dim=0).numpy() < 1e-6))

    if ae.is_overcomplete:
        cond_med = 1.0
        aux_ratio = float(aux_e_sum / max(sig_e_sum, 1e-12)) if ae.aux_dim > 0 else 0.0
    else:
        Zc = Z_cat.to(device)
        fc1, _, fc2 = ae.decoder_mlp[0], ae.decoder_mlp[1], ae.decoder_mlp[2]
        gp = gelu_derivative(F.linear(Zc, fc1.weight, fc1.bias))
        J = ae.dec_skip.weight.unsqueeze(0) + torch.einsum("cf,mf,fd->mcd", fc2.weight, gp, fc1.weight)
        _, S, _ = torch.linalg.svd(J, full_matrices=False)
        tol = S[:, :1] * max(J.shape[1], J.shape[2]) * 1e-6
        act = S > tol
        s_min = torch.where(act, S, torch.full_like(S, float("inf"))).min(dim=-1).values
        val = torch.isfinite(s_min) & (s_min > 1e-12)
        conds = (S[val, 0] / s_min[val]).cpu().numpy()
        cond_med = float(np.median(conds)) if len(conds) else float("nan")
        aux_ratio = 0.0

    return {
        "test_target_recon_mse": float(sq_err / max(1, n_elem)),
        "test_target_recon_mae": float(abs_err / max(1, n_elem)),
        "dead_channel_frac": dead_frac,
        "ttc_uncentered": float(np.mean(ttc_unc)),
        "ttc_centered": float(np.mean(ttc_cen)),
        "erank_centered": compute_effective_rank(Z_cat.numpy(), center=True),
        "jacobian_cond_median": cond_med,
        "test_aux_energy_ratio": aux_ratio,
        "aux_scale": float(ae.aux_scale.item()) if ae.is_overcomplete else 0.0,
    }


def run_phase4_stage2(variant_name, loss_recipe, args, ae, shift_anchor, tr_pack, va_pack, te_pack, device) -> dict:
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
                elif loss_recipe == "dense_cos5":
                    loss = 10.0 * F.mse_loss(zp, zy) + 5.0 * cosine_similarity_loss(zp - z_tr_mean, zy - z_tr_mean)
                elif loss_recipe == "dense_mse":
                    loss = 10.0 * F.mse_loss(zp, zy)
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


def run_phase4_dataset(
    ds_key: str,
    cfg: dict,
    tasks: list[tuple[str, int]],
    stage2_epochs: int = 50,
    gpu_type: str = "cuda",
) -> dict:
    is_over = cfg["d_model"] >= cfg["enc_in"]
    mode_tag = "Overcomplete OrthAux" if is_over else "Undercomplete PCA-SkipIso"
    print(
        f"\n================ PHASE 4 UNIFIED ({mode_tag}): {ds_key} (C={cfg['enc_in']} -> D={cfg['d_model']}) ================",
        flush=True,
    )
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
    snaps = {}
    if is_over:
        ae_g05 = train_unilatent_ae(X_tr, X_va_ctx, cfg, device, gamma=0.5, seed=42)
        ae_g10 = train_unilatent_ae(X_tr, X_va_ctx, cfg, device, gamma=1.0, seed=42)
        ae_g14 = train_unilatent_ae(X_tr, X_va_ctx, cfg, device, gamma=math.sqrt(2.0), seed=42)
        print(f"[{ds_key}] Trained U(g=0.5, 1.0, 1.41) AEs in {time.time() - t_ae:.1f}s", flush=True)
        snaps["UniLatent_g05"] = snapshot_unilatent_ae(ae_g05, te_ld_96, 96, device)
        snaps["UniLatent_g10"] = snapshot_unilatent_ae(ae_g10, te_ld_96, 96, device)
        snaps["UniLatent_g14"] = snapshot_unilatent_ae(ae_g14, te_ld_96, 96, device)
    else:
        ae_under = train_unilatent_ae(X_tr, X_va_ctx, cfg, device, gamma=1.0, seed=42)
        print(f"[{ds_key}] Trained undercomplete UniLatent AE in {time.time() - t_ae:.1f}s", flush=True)
        snaps["UniLatent_PCA_SkipIso"] = snapshot_unilatent_ae(ae_under, te_ld_96, 96, device)

    for k, sn in snaps.items():
        print(
            f"  [AE {k:22s}] ReconMSE={sn['test_target_recon_mse']:.2e} | Dead={sn['dead_channel_frac']*100:.1f}% | "
            f"κ={sn['jacobian_cond_median']:.2f} | TTC(unc/cen)={sn['ttc_uncentered']:.3f}/{sn['ttc_centered']:.3f} | "
            f"ERank_cen={sn['erank_centered']:.1f} | AuxE/SigE={sn['test_aux_energy_ratio']:.3f} (scale={sn['aux_scale']:.3f})",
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
            r = run_phase4_stage2("P0_RawObs", "raw", m_args, None, False, raw_packs[0], raw_packs[1], raw_packs[2], device)
            per_model_results[m_name].append(r)
            print(f"  [{m_name}] P0_RawObs              -> MSE={r['mse']:.4f} | MAE={r['mae']:.4f}", flush=True)

        # Cache ONE AE at a time (safe host RAM on Weather / Traffic)
        if is_over:
            ae_groups = [
                (ae_off, False, False, [("P1_Official_Latent", "official")]),
                (ae_g05, True, True, [("U1_UniLatent_g05", "dense_cos5")]),
                (ae_g10, True, True, [("U2_UniLatent_g10", "dense_cos5"), ("U3_UniLatent_g10_MSE", "dense_mse")]),
                (ae_g14, True, True, [("U4_UniLatent_g14", "dense_cos5")]),
            ]
        else:
            ae_groups = [
                (ae_off, False, False, [("P1_Official_Latent", "official")]),
                (ae_under, True, False, [("U2_UniLatent_g10", "dense_cos5"), ("U3_UniLatent_g10_MSE", "dense_mse")]),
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
                    r = run_phase4_stage2(v_name, rec, m_args, ae_m, sh_a, packs[0], packs[1], packs[2], device)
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

        # For undercomplete (Traffic, D < C), gamma has no auxiliary subspace, so U1/U4 == U2 identically
        if not is_over:
            for m_name in models:
                u2 = next(v for v in per_model_results[m_name] if v["variant"] == "U2_UniLatent_g10")
                u1 = dict(u2, variant="U1_UniLatent_g05")
                u4 = dict(u2, variant="U4_UniLatent_g14")
                per_model_results[m_name].extend([u1, u4])

        for m_name in models:
            task_outputs.append(
                {
                    "dataset": ds_key,
                    "model": m_name,
                    "pred_len": pl,
                    "C": cfg["enc_in"],
                    "D": cfg["d_model"],
                    "variants": per_model_results[m_name],
                }
            )
        del bx_tr, yt_tr, bx_va, yt_va, bx_te, yt_te, raw_packs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if is_over:
        del ae_off, ae_g05, ae_g10, ae_g14
    else:
        del ae_off, ae_under
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"dataset": ds_key, "C": cfg["enc_in"], "D": cfg["d_model"], "ae_snapshots": snaps, "tasks": task_outputs}
