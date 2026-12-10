"""
Representation-Learning Pipeline Architectures & Losses for LatentTSF Critique.

Implements a strict single-variable ablation ladder (P0 -> P6):
  - P0_RawObs:           Direct observation-space TSF (standard MSE).
  - P0_RawObs_RevIN:     Direct observation-space TSF wrapped in causal window RevIN.
  - P1_Official_Latent:  Official frozen ReLU-MAE AE + official Stage-2 (10*MSE + 15*Cos).
  - P2_NoCosBias:        Official frozen ReLU-MAE AE + pure Euclidean Latent MSE (beta=0).
  - P3_JacMetric:        Official frozen ReLU-MAE AE + Detached Jacobian-Metric Stage-2 Loss:
                           ||J_D(z_y)(z_y - z_pred)||_2^2 + lambda_iso * ||z_y - z_pred||_2^2
                         (strictly convex quadratic in z_pred; zero ReLU-kink backprop).
  - P4_IsoFullAE:        Full-space Isometric State AE (2-layer GELU, NO final ReLU, exact
                         same parameter count as official AE, trained with MSE+L1 + VICReg
                         zero-mean/unit-std/decorrelation + scale-invariant spherical
                         Jacobian-isometry penalty driving kappa(J_D) -> 1) + JacMetric Stage-2.
  - P5_EquivStateAE:     Causal Window-Anchored Shift/Scale Equivariance ((X, Y) anchored
                         solely to X's causal (mu_X, std_X)) + IsoFullAE + JacMetric Stage-2.
  - P6_KoopmanCausalAE:  Strictly causal multi-scale delay-embedding state encoder
                         [x_t, dx_t, x_t - MA_6, x_t - MA_24] -> R^D with instantaneous
                         isometric readout D(z_t) -> x_t and Stage-1 multi-horizon Koopman
                         linear-predictability prior (K_1, K_24) + Window-Anchored Equivariance
                         + JacMetric Stage-2.
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


SQRT_2 = math.sqrt(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def gelu_derivative(s: torch.Tensor) -> torch.Tensor:
    """Exact derivative of PyTorch's default exact GELU(s) = 0.5 * s * (1 + erf(s / sqrt(2)))."""
    cdf = 0.5 * (1.0 + torch.erf(s / SQRT_2))
    pdf = INV_SQRT_2PI * torch.exp(-0.5 * (s * s))
    return cdf + s * pdf


def mlp_decoder_jvp(decoder: nn.Sequential, z: torch.Tensor, dz: torch.Tensor) -> torch.Tensor:
    """
    Exact Jacobian-vector product J_D(z) @ dz for a 2-layer ReLU or GELU MLP decoder,
    with J_D(z) detached so the resulting quadratic loss ||J_D(z_y)(z_y - z_pred)||^2
    is strictly convex in z_pred with zero non-convex kink backprop.

    z, dz: (..., D) -> out: (..., C)
    """
    fc1, act, fc2 = decoder[0], decoder[1], decoder[2]
    with torch.no_grad():
        s = F.linear(z, fc1.weight, fc1.bias)
        if isinstance(act, nn.ReLU):
            g_prime = (s > 0).to(z.dtype)
        elif isinstance(act, nn.GELU):
            g_prime = gelu_derivative(s)
        else:
            raise ValueError(f"Unsupported decoder activation: {act}")
    h = F.linear(dz, fc1.weight, None) * g_prime
    return F.linear(h, fc2.weight, None)


def differentiable_decoder_iso_penalty(decoder: nn.Sequential, z_flat: torch.Tensor, n_probes: int = 4) -> torch.Tensor:
    """
    Scale-invariant spherical fourth-moment Jacobian-isometry regularizer on D(z).
    Drives all active singular values of J_D(z) to be equal (kappa(J_D) -> 1)
    without fighting overall reconstruction scale:
      - When D >= C: probes u = J_D(z)^T v for unit random v in S^{C-1} (drives J J^T -> c I_C).
      - When D <  C: probes w = J_D(z) r   for unit random r in S^{D-1} (drives J^T J -> c I_D).
    """
    fc1, act, fc2 = decoder[0], decoder[1], decoder[2]
    D = fc1.in_features
    C = fc2.out_features

    m = z_flat.shape[0]
    if m > 512:
        idx = torch.randperm(m, device=z_flat.device)[:512]
        z_sub = z_flat[idx]
    else:
        z_sub = z_flat
    B = z_sub.shape[0]

    s = F.linear(z_sub, fc1.weight, fc1.bias)  # (B, d_ff)
    if isinstance(act, nn.GELU):
        g_prime = gelu_derivative(s)
    elif isinstance(act, nn.ReLU):
        g_prime = (s > 0).to(z_sub.dtype)
    else:
        raise ValueError(f"Unsupported activation in isometry penalty: {act}")

    q_list = []
    if D >= C:
        for _ in range(n_probes):
            v = torch.randn(B, C, device=z_sub.device, dtype=z_sub.dtype)
            v = v / torch.linalg.norm(v, dim=-1, keepdim=True).clamp_min(1e-12)
            # u = J^T v = ((v @ W2) * g_prime) @ W1
            u_hid = F.linear(v, fc2.weight.T, None) * g_prime  # (B, d_ff)
            u = F.linear(u_hid, fc1.weight.T, None)            # (B, D)
            q_list.append((u * u).sum(dim=-1))                 # (B,)
    else:
        for _ in range(n_probes):
            r = torch.randn(B, D, device=z_sub.device, dtype=z_sub.dtype)
            r = r / torch.linalg.norm(r, dim=-1, keepdim=True).clamp_min(1e-12)
            # w = J r = ((r @ W1^T) * g_prime) @ W2^T
            w_hid = F.linear(r, fc1.weight, None) * g_prime    # (B, d_ff)
            w = F.linear(w_hid, fc2.weight, None)              # (B, C)
            q_list.append((w * w).sum(dim=-1))                 # (B,)

    Q = torch.stack(q_list, dim=-1)  # (B, n_probes)
    q_mean = Q.mean(dim=-1, keepdim=True).detach().clamp_min(1e-6)
    # Also softly prevent complete norm collapse (q_mean -> 0)
    collapse_guard = F.relu(0.1 - Q.mean(dim=-1)).mean()
    dispersion = (((Q / q_mean) - 1.0) ** 2).mean()
    return dispersion + collapse_guard


def vicreg_latent_regularizer(z_flat: torch.Tensor) -> torch.Tensor:
    """
    Zero-center, unit-variance, decorrelated latent manifold regularizer:
      - Eliminates positive-orthant mean cone offset.
      - Prevents dead channels and 1000x channel scale imbalance.
      - Decorrelates latent axes for channel-independent backbones.
    """
    M, D = z_flat.shape
    mean_loss = (z_flat.mean(dim=0) ** 2).mean()
    stds = torch.sqrt(z_flat.var(dim=0, unbiased=False) + 1e-4)
    std_loss = F.relu(1.0 - stds).mean() + 0.1 * ((stds - 1.0) ** 2).mean()

    if M > 2048:
        idx = torch.randperm(M, device=z_flat.device)[:2048]
        z_sub = z_flat[idx]
    else:
        z_sub = z_flat
    zc = z_sub - z_sub.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(1, z_sub.shape[0] - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag * off_diag).sum() / (D * max(1, D - 1))
    return mean_loss + std_loss + cov_loss


class IsoFullAutoEncoder(nn.Module):
    """
    Full-space Isometric Point-Wise AutoEncoder (P4 & P5).
    Identical parameter count to official AutoEncoder, replacing ReLU-ended
    cone embedding with unconstrained GELU MLP regularized for unit scale,
    zero dead channels, and conformal decoder isometry (kappa(J_D) -> 1).
    """

    is_causal_seq = False

    def __init__(self, enc_in: int, d_model: int, d_ff: int):
        super().__init__()
        self.enc_in = enc_in
        self.d_model = d_model
        self.d_ff = d_ff

        self.encoder = nn.Sequential(
            nn.Linear(enc_in, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, enc_in),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def encode_seq(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


class CausalKoopmanAutoEncoder(nn.Module):
    """
    Strictly Causal Delay-Embedding + Koopman-Regularized State AutoEncoder (P6).

    Lifts non-Markovian observations x_t into a true dynamical state z_t in R^D
    using strictly causal multi-scale observables:
      phi_t = [x_t, x_t - x_{t-1}, x_t - CausalMA_6(x)_t, x_t - CausalMA_24(x)_t] in R^{4C},
    while keeping the observation readout D(z_t) -> x_t purely instantaneous.
    Extra (D - C) dimensions in ker(J_D) are explicitly trained via linear
    Koopman operators (K_1, K_24) to encode linearly predictable momentum/phase.
    """

    is_causal_seq = True

    def __init__(self, enc_in: int, d_model: int, d_ff: int):
        super().__init__()
        self.enc_in = enc_in
        self.d_model = d_model
        self.d_ff = d_ff

        self.encoder = nn.Sequential(
            nn.Linear(4 * enc_in, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, enc_in),
        )
        # Auxiliary Stage-1 linear Koopman transition operators
        self.K1 = nn.Linear(d_model, d_model, bias=False)
        self.K24 = nn.Linear(d_model, d_model, bias=False)
        nn.init.eye_(self.K1.weight)
        nn.init.eye_(self.K24.weight)

    @staticmethod
    def _causal_ma(x: torch.Tensor, window: int) -> torch.Tensor:
        # x: (B, T, C)
        xt = x.permute(0, 2, 1)  # (B, C, T)
        padded = F.pad(xt, (window - 1, 0), mode="replicate")
        ma = F.avg_pool1d(padded, kernel_size=window, stride=1)
        return ma.permute(0, 2, 1)

    def causal_observables(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, C) -> phi: (B, T, 4*C), strictly causal (phi_t depends only on x_{<=t})."""
        dx1 = torch.zeros_like(x)
        dx1[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
        dev6 = x - self._causal_ma(x, 6)
        dev24 = x - self._causal_ma(x, 24)
        return torch.cat([x, dx1, dev6, dev24], dim=-1)

    def encode_seq(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(0)
            return self.encoder(self.causal_observables(x)).squeeze(0)
        return self.encoder(self.causal_observables(x))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode_seq(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode_seq(x))

    def koopman_loss(self, z_seq: torch.Tensor) -> torch.Tensor:
        """z_seq: (B, T, D) -> multi-step linear transition predictability loss."""
        loss_1 = F.mse_loss(self.K1(z_seq[:, :-1, :]), z_seq[:, 1:, :])
        if z_seq.shape[1] > 24:
            loss_24 = F.mse_loss(self.K24(z_seq[:, :-24, :]), z_seq[:, 24:, :])
            return 0.5 * (loss_1 + loss_24)
        return loss_1


def assert_strict_causality(ae: CausalKoopmanAutoEncoder, device) -> float:
    """Runtime mathematical proof of zero future label leakage across X -> Y boundary."""
    ae.eval()
    with torch.no_grad():
        x_part = torch.randn(2, 64, ae.enc_in, device=device)
        y_part = torch.randn(2, 32, ae.enc_in, device=device)
        z_x_only = ae.encode_seq(x_part)
        z_concat_prefix = ae.encode_seq(torch.cat([x_part, y_part], dim=1))[:, :64, :]
        max_diff = float((z_x_only - z_concat_prefix).abs().max().item())
    assert max_diff < 1e-5, f"Causality violation detected: max_diff={max_diff}"
    return max_diff


def verify_gelu_jvp_against_autograd(decoder: nn.Sequential, D: int, device) -> float:
    """Runtime check that analytical GELU JVP matches PyTorch autograd JVP."""
    decoder.eval()
    z = torch.randn(4, D, device=device)
    dz = torch.randn(4, D, device=device)
    jvp_ana = mlp_decoder_jvp(decoder, z, dz)
    _, jvp_auto = torch.autograd.functional.jvp(lambda inp: decoder(inp), (z,), (dz,))
    err = float((jvp_ana - jvp_auto).abs().max().item())
    assert err < 1e-4, f"Analytical GELU JVP mismatch vs autograd: err={err}"
    return err


def compute_window_anchor(batch_x: torch.Tensor, eps: float = 1e-5):
    """Compute causal lookback (mu_X, std_X) strictly from batch_x: (B, L, C)."""
    mu = batch_x.mean(dim=1, keepdim=True).detach()
    std = torch.sqrt(batch_x.var(dim=1, keepdim=True, unbiased=False) + eps).detach()
    return mu, std
