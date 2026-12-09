"""
Principled Latent-AdaY (Factorized, Multiplicative, with L_Hybrid)
plus capacity-matched baselines, leak-free delayed online queue,
latent geometry metrics (TTC, Effective Rank), and pre-experiment
viability diagnostics.
"""

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from scipy.stats import chi2 as _scipy_chi2
except ImportError:  # pragma: no cover
    _scipy_chi2 = None


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    params = module.parameters()
    if trainable_only:
        return sum(p.numel() for p in params if p.requires_grad)
    return sum(p.numel() for p in params)


class _FactorizedBackbone(nn.Module):
    """
    Lightweight factorized temporal + channel residual MLP operating on (B, H, D_in)
    and emitting a bounded adjustment in [-delta, +delta] of shape (B, H, D_out).

    Complexity is O((D_in + D_out) * r + H * h_mid) rather than O(H * D * d_hid).
    Uses LayerNorm throughout (safe for batch_size=1 online streaming) and exact
    zero-initialization on the output projection so step-0 forward is strict identity.
    """

    def __init__(
        self,
        pred_len: int,
        in_dim: int,
        out_dim: int,
        delta: float = 0.1,
        rank: int = 32,
        temporal_hidden: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        if pred_len <= 0 or in_dim <= 0 or out_dim <= 0:
            raise ValueError(
                f"pred_len ({pred_len}), in_dim ({in_dim}), out_dim ({out_dim}) must be > 0"
            )
        if delta < 0.0:
            raise ValueError(f"delta must be >= 0, got {delta}")

        self.pred_len = pred_len
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.delta = float(delta)

        r = max(1, min(int(rank), max(in_dim, out_dim)))
        h_mid = max(1, min(int(temporal_hidden), pred_len))
        self.rank = r
        self.temporal_hidden = h_mid

        # 1. Channel bottleneck down-projection: (B, H, in_dim) -> (B, H, r)
        self.in_proj = nn.Linear(in_dim, r)
        self.in_norm = nn.LayerNorm(r)

        # 2. Temporal mixing across horizon H (shared across r bottleneck channels)
        self.temp_fc1 = nn.Linear(pred_len, h_mid)
        self.temp_fc2 = nn.Linear(h_mid, pred_len)
        self.temp_norm = nn.LayerNorm(r)

        # 3. Cross-channel mixing & up-projection: (B, H, r) -> (B, H, out_dim)
        self.chan_fc1 = nn.Linear(r, r)
        self.chan_norm = nn.LayerNorm(r)
        self.out_proj = nn.Linear(r, out_dim)
        self.drop = nn.Dropout(dropout)

        # Exact zero-init guarantees delta * tanh(0) == 0 at initialization
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.pred_len or x.shape[2] != self.in_dim:
            raise ValueError(
                f"Expected shape (B, {self.pred_len}, {self.in_dim}), got {tuple(x.shape)}"
            )
        h = F.gelu(self.in_norm(self.in_proj(x)))  # (B, H, r)
        t = h.transpose(1, 2)  # (B, r, H)
        t = self.temp_fc2(self.drop(F.gelu(self.temp_fc1(t))))  # (B, r, H)
        h = self.temp_norm(h + t.transpose(1, 2))  # (B, H, r)
        h = F.gelu(self.chan_norm(self.chan_fc1(h)))  # (B, H, r)
        return self.delta * torch.tanh(self.out_proj(self.drop(h)))  # (B, H, out_dim)


class FactorizedLatentAdaY(nn.Module):
    """
    Principled Latent-AdaY: Factorized, Multiplicative (or sigma_Z-scaled additive)
    delta-Adapter operating on frozen LatentTSF predicted latent states Z_pred (B, H, D).

    Default multiplicative form:
        Z_tilde = Z_pred * (1 + delta * tanh(A_phi(Z_pred)))
    """

    def __init__(
        self,
        pred_len: int,
        d_model: int,
        delta: float = 0.1,
        rank: int = 32,
        temporal_hidden: int = 64,
        dropout: float = 0.0,
        form: str = "mul",
        relu_clamp: bool = False,
    ):
        super().__init__()
        if form not in ("mul", "add_scaled", "add"):
            raise ValueError(f"Unsupported form '{form}'; choose from 'mul', 'add_scaled', 'add'")
        self.pred_len = pred_len
        self.d_model = d_model
        self.delta = float(delta)
        self.form = form
        self.relu_clamp = bool(relu_clamp)

        self.net = _FactorizedBackbone(
            pred_len=pred_len,
            in_dim=d_model,
            out_dim=d_model,
            delta=delta,
            rank=rank,
            temporal_hidden=temporal_hidden,
            dropout=dropout,
        )
        # Per-channel training latent std used when form == "add_scaled"
        self.register_buffer("latent_std", torch.ones(1, 1, d_model))

    def set_latent_std(self, std_tensor: torch.Tensor) -> None:
        self.latent_std.copy_(std_tensor.detach().to(self.latent_std.device).view(1, 1, self.d_model))

    def raw_delta(self, z_pred: torch.Tensor) -> torch.Tensor:
        return self.net(z_pred)

    def forward(self, z_pred: torch.Tensor) -> torch.Tensor:
        adj = self.raw_delta(z_pred)
        if self.form == "mul":
            z_tilde = z_pred * (1.0 + adj)
        elif self.form == "add_scaled":
            z_tilde = z_pred + adj * self.latent_std
        else:
            z_tilde = z_pred + adj

        if self.relu_clamp:
            z_tilde = F.relu(z_tilde)
        return z_tilde


class FactorizedLatentAdaX(nn.Module):
    """
    Principled Latent-AdaX: Factorized input-side delta-Adapter operating on the
    frozen encoded lookback Z_X (B, L, D) BEFORE the frozen Stage-2 forecaster F.

    Default multiplicative form:
        Z_X_tilde = Z_X * (1 + delta * tanh(A_phi(Z_X)))
    Also supports 'add_scaled' (sigma_Z-scaled additive) and 'add'.
    Exact zero-init guarantees Z_X_tilde == Z_X at step 0; LayerNorm is B=1 safe.
    """

    def __init__(
        self,
        seq_len: int,
        d_model: int,
        delta: float = 0.1,
        rank: int = 32,
        temporal_hidden: int = 32,
        dropout: float = 0.0,
        form: str = "mul",
        relu_clamp: bool = False,
    ):
        super().__init__()
        if form not in ("mul", "add_scaled", "add"):
            raise ValueError(f"Unsupported form '{form}'; choose from 'mul', 'add_scaled', 'add'")
        self.seq_len = seq_len
        self.d_model = d_model
        self.delta = float(delta)
        self.form = form
        self.relu_clamp = bool(relu_clamp)

        self.net = _FactorizedBackbone(
            pred_len=seq_len,
            in_dim=d_model,
            out_dim=d_model,
            delta=delta,
            rank=rank,
            temporal_hidden=temporal_hidden,
            dropout=dropout,
        )
        self.register_buffer("latent_std", torch.ones(1, 1, d_model))

    def set_latent_std(self, std_tensor: torch.Tensor) -> None:
        self.latent_std.copy_(std_tensor.detach().to(self.latent_std.device).view(1, 1, self.d_model))

    def raw_delta(self, z_x: torch.Tensor) -> torch.Tensor:
        return self.net(z_x)

    def forward(self, z_x: torch.Tensor) -> torch.Tensor:
        adj = self.raw_delta(z_x)
        if self.form == "mul":
            z_x_tilde = z_x * (1.0 + adj)
        elif self.form == "add_scaled":
            z_x_tilde = z_x + adj * self.latent_std
        else:
            z_x_tilde = z_x + adj

        if self.relu_clamp:
            z_x_tilde = F.relu(z_x_tilde)
        return z_x_tilde


class FactorizedLatentAdaXY(nn.Module):
    """
    Composite Latent-AdaX+Y: combines input-side nudging before frozen F
    with output-side residual correction after frozen F.
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        d_model: int,
        delta_x: float = 0.1,
        delta_y: float = 0.1,
        rank: int = 32,
        temporal_hidden_x: int = 32,
        temporal_hidden_y: int = 64,
        dropout: float = 0.0,
        form: str = "mul",
        relu_clamp: bool = False,
    ):
        super().__init__()
        self.ada_x = FactorizedLatentAdaX(
            seq_len=seq_len,
            d_model=d_model,
            delta=delta_x,
            rank=rank,
            temporal_hidden=temporal_hidden_x,
            dropout=dropout,
            form=form,
            relu_clamp=relu_clamp,
        )
        self.ada_y = FactorizedLatentAdaY(
            pred_len=pred_len,
            d_model=d_model,
            delta=delta_y,
            rank=rank,
            temporal_hidden=temporal_hidden_y,
            dropout=dropout,
            form=form,
            relu_clamp=relu_clamp,
        )

    def set_latent_std(self, std_tensor: torch.Tensor) -> None:
        self.ada_x.set_latent_std(std_tensor)
        self.ada_y.set_latent_std(std_tensor)

    def adapt_x(self, z_x: torch.Tensor) -> torch.Tensor:
        return self.ada_x(z_x)

    def adapt_y(self, z_pred: torch.Tensor) -> torch.Tensor:
        return self.ada_y(z_pred)


class FactorizedObsAdaY(nn.Module):
    """
    Capacity-matched observation-space delta-Adapter baseline:
        Y_tilde = Y_pred + delta * tanh(A_phi(Y_pred))   (form == 'add')
        Y_tilde = Y_pred * (1 + delta * tanh(A_phi(Y_pred)))  (form == 'mul')
    """

    def __init__(
        self,
        pred_len: int,
        c_out: int,
        delta: float = 0.1,
        rank: int = 32,
        temporal_hidden: int = 64,
        dropout: float = 0.0,
        form: str = "add",
    ):
        super().__init__()
        if form not in ("add", "mul"):
            raise ValueError(f"Unsupported form '{form}' for ObsAdaY; choose 'add' or 'mul'")
        self.pred_len = pred_len
        self.c_out = c_out
        self.delta = float(delta)
        self.form = form
        self.net = _FactorizedBackbone(
            pred_len=pred_len,
            in_dim=c_out,
            out_dim=c_out,
            delta=delta,
            rank=rank,
            temporal_hidden=temporal_hidden,
            dropout=dropout,
        )

    def forward(self, y_pred: torch.Tensor) -> torch.Tensor:
        adj = self.net(y_pred)
        if self.form == "mul":
            return y_pred * (1.0 + adj)
        return y_pred + adj


class FactorizedLatentToObsAdaY(nn.Module):
    """
    Theoretical Data-Processing-Inequality control baseline:
    Conditions on predicted latent states Z_pred (B, H, D) but applies the
    bounded residual correction directly in observation space Y_pred (B, H, C):
        Y_tilde = Y_pred + delta * tanh(A_phi(Z_pred))   (form == 'add')
        Y_tilde = Y_pred * (1 + delta * tanh(A_phi(Z_pred)))  (form == 'mul')
    """

    def __init__(
        self,
        pred_len: int,
        d_model: int,
        c_out: int,
        delta: float = 0.1,
        rank: int = 32,
        temporal_hidden: int = 64,
        dropout: float = 0.0,
        form: str = "add",
    ):
        super().__init__()
        if form not in ("add", "mul"):
            raise ValueError(f"Unsupported form '{form}' for LatentToObsAdaY; choose 'add' or 'mul'")
        self.pred_len = pred_len
        self.d_model = d_model
        self.c_out = c_out
        self.delta = float(delta)
        self.form = form
        self.net = _FactorizedBackbone(
            pred_len=pred_len,
            in_dim=d_model,
            out_dim=c_out,
            delta=delta,
            rank=rank,
            temporal_hidden=temporal_hidden,
            dropout=dropout,
        )

    def forward(self, z_pred: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
        adj = self.net(z_pred)
        if self.form == "mul":
            return y_pred * (1.0 + adj)
        return y_pred + adj


def per_step_cosine_loss(z_pred: torch.Tensor, z_target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Matches LatentTSF's my_train.py cosine_similarity_loss:
    1 - mean_{b, t} cos(z_pred[b, t, :], z_target[b, t, :]).
    """
    pred_flat = z_pred.reshape(-1, z_pred.shape[-1])
    target_flat = z_target.reshape(-1, z_target.shape[-1])
    cos_sim = F.cosine_similarity(pred_flat, target_flat, dim=-1, eps=eps)
    return 1.0 - cos_sim.mean()


class HybridLatentAdapterLoss(nn.Module):
    """
    L_Hybrid(phi) = obs_weight * MSE(Y_tilde, Y_true)
                  + lambda_z * (latent_mse_weight * MSE(Z_tilde, Z_true)
                                + latent_cos_weight * (1 - cos(Z_tilde, Z_true)))

    Supports clean ablations:
      - Hybrid (default): obs_weight=1.0, lambda_z=0.1
      - Pure Obs:         obs_weight=1.0, lambda_z=0.0
      - Pure Latent:      obs_weight=0.0, lambda_z=1.0
    """

    def __init__(
        self,
        obs_weight: float = 1.0,
        lambda_z: float = 0.1,
        latent_mse_weight: float = 1.0,
        latent_cos_weight: float = 1.0,
    ):
        super().__init__()
        self.obs_weight = float(obs_weight)
        self.lambda_z = float(lambda_z)
        self.latent_mse_weight = float(latent_mse_weight)
        self.latent_cos_weight = float(latent_cos_weight)

    def forward(
        self,
        y_tilde: torch.Tensor,
        y_true: torch.Tensor,
        z_tilde: Optional[torch.Tensor] = None,
        z_true: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        obs_loss = F.mse_loss(y_tilde, y_true)
        zero = torch.zeros((), device=y_tilde.device, dtype=y_tilde.dtype)

        if z_tilde is not None and z_true is not None:
            latent_mse = F.mse_loss(z_tilde, z_true)
            latent_cos = per_step_cosine_loss(z_tilde, z_true)
            latent_loss = (
                self.latent_mse_weight * latent_mse
                + self.latent_cos_weight * latent_cos
            )
        else:
            latent_mse = zero
            latent_cos = zero
            latent_loss = zero

        total = zero
        if self.obs_weight != 0.0:
            total = total + self.obs_weight * obs_loss
        if self.lambda_z != 0.0 and z_tilde is not None and z_true is not None:
            total = total + self.lambda_z * latent_loss

        return {
            "total": total,
            "obs": obs_loss,
            "latent": latent_loss,
            "latent_mse": latent_mse,
            "latent_cos": latent_cos,
        }


@dataclass
class OnlineRecord:
    origin_idx: int
    z_pred: torch.Tensor
    y_pred: torch.Tensor
    y_true: torch.Tensor
    z_y: torch.Tensor
    z_x: Optional[torch.Tensor] = None
    x_mark: Optional[torch.Tensor] = None
    y_mark: Optional[torch.Tensor] = None


class DelayedOnlineQueue:
    """
    Strictly leak-free FIFO delay buffer for online streaming TTA.

    A forecast issued at time origin `t_0` covering `[t_0, t_0 + pred_len)` is only
    released for adapter updates once `current_origin >= t_0 + pred_len`, ensuring
    all `pred_len` ground-truth steps have strictly elapsed. Works for any stride
    `step >= 1` and caches frozen `(z_pred, y_pred, z_y)` (plus optional `z_x`,
    `x_mark`, `y_mark` for Ada-X / Ada-X+Y) so frozen E need not be re-executed.
    """

    def __init__(self, pred_len: int):
        if pred_len <= 0:
            raise ValueError(f"pred_len must be > 0, got {pred_len}")
        self.pred_len = int(pred_len)
        self._queue: deque[OnlineRecord] = deque()

    def __len__(self) -> int:
        return len(self._queue)

    def push(
        self,
        origin_idx: int,
        z_pred: torch.Tensor,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        z_y: torch.Tensor,
        z_x: Optional[torch.Tensor] = None,
        x_mark: Optional[torch.Tensor] = None,
        y_mark: Optional[torch.Tensor] = None,
    ) -> None:
        self._queue.append(
            OnlineRecord(
                origin_idx=int(origin_idx),
                z_pred=z_pred.detach().cpu(),
                y_pred=y_pred.detach().cpu(),
                y_true=y_true.detach().cpu(),
                z_y=z_y.detach().cpu(),
                z_x=z_x.detach().cpu() if z_x is not None else None,
                x_mark=x_mark.detach().cpu() if x_mark is not None else None,
                y_mark=y_mark.detach().cpu() if y_mark is not None else None,
            )
        )

    def pop_ready(self, current_origin: int) -> List[OnlineRecord]:
        ready: List[OnlineRecord] = []
        cur = int(current_origin)
        while self._queue and (self._queue[0].origin_idx + self.pred_len <= cur):
            ready.append(self._queue.popleft())
        return ready


def _to_tensor_3d(x) -> torch.Tensor:
    if isinstance(x, np.ndarray):
        t = torch.from_numpy(x)
    else:
        t = x.detach().cpu()
    if t.ndim != 3:
        raise ValueError(f"Expected 3D tensor (N, H, D), got {tuple(t.shape)}")
    return t.float()


def compute_ttc(z) -> float:
    """
    Temporal Transition Consistency (LatentTSF Sec. 5.6):
    Mean cosine similarity between adjacent latent steps z_t and z_{t+1}.
    """
    t = _to_tensor_3d(z)
    if t.shape[1] < 2:
        return float("nan")
    z_curr = t[:, :-1, :].reshape(-1, t.shape[-1])
    z_next = t[:, 1:, :].reshape(-1, t.shape[-1])
    cos = F.cosine_similarity(z_curr, z_next, dim=-1, eps=1e-8)
    return float(cos.mean().item())


def compute_effective_rank(z, max_rows: int = 4096) -> float:
    """
    Roy & Vetterli (2007) Effective Rank of latent matrix Z in R^{M x D}:
        ERank(Z) = exp(-sum_k p_k log p_k),  p_k = sigma_k / sum_j sigma_j.
    """
    t = _to_tensor_3d(z).reshape(-1, _to_tensor_3d(z).shape[-1])
    if t.shape[0] > max_rows:
        idx = torch.linspace(0, t.shape[0] - 1, steps=max_rows).long()
        t = t[idx]
    sv = torch.linalg.svdvals(t.double())
    sv_sum = sv.sum().item()
    if sv_sum <= 1e-12:
        return 0.0
    p = sv / sv_sum
    p = p[p > 1e-12]
    entropy = -(p * torch.log(p)).sum().item()
    return float(np.exp(entropy))


def compute_latent_geometry(z_pred, z_true) -> Dict[str, float]:
    """
    Computes LatentTSF representation-quality & alignment metrics between
    predicted latent states z_pred and ground-truth latent states z_true.
    """
    zp = _to_tensor_3d(z_pred)
    zt = _to_tensor_3d(z_true)
    latent_mse = float(F.mse_loss(zp, zt).item())
    latent_cos = float(1.0 - per_step_cosine_loss(zp, zt).item())
    return {
        "latent_mse": latent_mse,
        "latent_cos_sim": latent_cos,
        "ttc_pred": compute_ttc(zp),
        "ttc_true": compute_ttc(zt),
        "erank_pred": compute_effective_rank(zp),
        "erank_true": compute_effective_rank(zt),
    }


def _extract_mlp_decoder_weights(encoder: nn.Module) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]]:
    """
    Extract (W_d1, b_d1, W_d2, act_name) from LatentTSF's 2-layer MLP AutoEncoder decoder.
    Supports ReLU, GELU, and SiLU hidden activations. Returns None otherwise.
    """
    enc = encoder.module if isinstance(encoder, nn.DataParallel) else encoder
    dec = getattr(enc, "decoder", None)
    if not isinstance(dec, nn.Sequential) or len(dec) < 3:
        return None
    if isinstance(dec[0], nn.Linear) and isinstance(dec[2], nn.Linear):
        if isinstance(dec[1], nn.ReLU):
            act_name = "relu"
        elif isinstance(dec[1], nn.GELU):
            act_name = "gelu"
        elif isinstance(dec[1], nn.SiLU):
            act_name = "silu"
        elif isinstance(dec[1], nn.Softplus):
            act_name = "softplus"
        else:
            return None
        return dec[0].weight.detach(), dec[0].bias.detach(), dec[2].weight.detach(), act_name
    return None


def _activation_derivative(u: torch.Tensor, act_name: str) -> torch.Tensor:
    """Exact elementwise derivative sigma'(u) for ReLU, GELU (exact erf), and SiLU."""
    if act_name == "relu":
        return (u > 0).to(u.dtype)
    elif act_name == "gelu":
        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        inv_sqrt2pi = 1.0 / np.sqrt(2.0 * np.pi)
        cdf = 0.5 * (1.0 + torch.erf(u * inv_sqrt2))
        pdf = inv_sqrt2pi * torch.exp(-0.5 * u * u)
        return cdf + u * pdf
    elif act_name == "silu":
        sig = torch.sigmoid(u)
        return sig * (1.0 + u * (1.0 - sig))
    elif act_name == "softplus":
        return torch.sigmoid(u)
    raise ValueError(f"Unsupported activation derivative: {act_name}")


def _ljung_box_on_series(series_1d: np.ndarray, lags: int = 24) -> Tuple[float, float]:
    """
    Computes Ljung-Box Q statistic and chi-square p-value for a 1D residual series.
    """
    x = np.asarray(series_1d, dtype=np.float64)
    n = len(x)
    max_lag = min(lags, max(1, n // 4))
    x = x - x.mean()
    denom = float(np.dot(x, x))
    if denom <= 1e-12 or n <= max_lag + 1:
        return 0.0, 1.0
    q_stat = 0.0
    for k in range(1, max_lag + 1):
        r_k = float(np.dot(x[:-k], x[k:]) / denom)
        q_stat += (r_k * r_k) / (n - k)
    q_stat *= n * (n + 2)
    if _scipy_chi2 is not None:
        p_val = float(_scipy_chi2.sf(q_stat, df=max_lag))
    else:
        p_val = float("nan")
    return float(q_stat), p_val


@torch.no_grad()
def run_pre_diagnostics(
    encoder: nn.Module,
    forecaster: nn.Module,
    data_loader,
    device: torch.device,
    pred_len: int,
    delta: float = 0.1,
    label_len: int = 0,
    encoder_type: str = "AE",
    latent_norm: Optional[nn.Module] = None,
    f_dim: int = 0,
    max_batches: int = 16,
    max_jacobian_samples: int = 256,
) -> Dict[str, object]:
    """
    Runs the 5 falsifiable pre-experiment theoretical viability checks from
    theoretical_viability_analysis.md on a frozen (AE, Forecaster) pair:
      1. Latent residual autocorrelation & Ljung-Box test
      2. Decoder headroom (AE reconstruction MSE vs frozen forecast MSE)
      3. Decoder Jacobian conditioning kappa(J_t) & active row-space signal ratio
      4. Latent per-channel scale sigma_d(Z_Y), dead ReLU channels, negative prediction rate
      5. ReLU hyperplane distance margin vs Euclidean trust-region radius delta * sqrt(D)
    """
    encoder.eval()
    forecaster.eval()
    enc_unwrapped = encoder.module if isinstance(encoder, nn.DataParallel) else encoder

    z_preds_list, z_trues_list = [], []
    y_preds_list, y_recons_list, y_trues_list = [], [], []

    for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(data_loader):
        if max_batches is not None and i >= max_batches:
            break
        batch_x = batch_x.float().to(device)
        batch_y = batch_y.float().to(device)
        batch_x_mark = batch_x_mark.float().to(device)
        batch_y_mark = batch_y_mark.float().to(device)
        y_target = batch_y[:, -pred_len:, :]

        z_x = enc_unwrapped.encode_seq(batch_x) if encoder_type == "MAE" else enc_unwrapped.encode(batch_x)
        if latent_norm is not None:
            z_x = latent_norm(z_x)
        z_y = enc_unwrapped.encode_seq(y_target) if encoder_type == "MAE" else enc_unwrapped.encode(y_target)

        d_model = z_x.shape[-1]
        dec_inp = torch.zeros(z_x.size(0), pred_len, d_model, device=device, dtype=z_x.dtype)
        if label_len > 0:
            dec_inp = torch.cat([z_x[:, -label_len:, :], dec_inp], dim=1)

        z_pred = forecaster(z_x, batch_x_mark, dec_inp, batch_y_mark)[:, -pred_len:, :]
        y_pred = enc_unwrapped.decode_seq(z_pred) if encoder_type == "MAE" else enc_unwrapped.decode(z_pred)
        y_recon = enc_unwrapped.decode_seq(z_y) if encoder_type == "MAE" else enc_unwrapped.decode(z_y)

        z_preds_list.append(z_pred.cpu())
        z_trues_list.append(z_y.cpu())
        y_preds_list.append(y_pred[:, :, f_dim:].cpu())
        y_recons_list.append(y_recon[:, :, f_dim:].cpu())
        y_trues_list.append(y_target[:, :, f_dim:].cpu())

    z_preds = torch.cat(z_preds_list, dim=0)  # (N, H, D)
    z_trues = torch.cat(z_trues_list, dim=0)  # (N, H, D)
    y_preds = torch.cat(y_preds_list, dim=0)  # (N, H, C)
    y_recons = torch.cat(y_recons_list, dim=0)  # (N, H, C)
    y_trues = torch.cat(y_trues_list, dim=0)  # (N, H, C)
    r_z = z_trues - z_preds  # (N, H, D)
    N, H, D = z_preds.shape
    C = y_trues.shape[-1]

    # 1. Latent residual autocorrelation & Ljung-Box
    lags_to_check = [k for k in (1, 6, 12, 24) if k < H]
    acf_by_lag: Dict[str, float] = {}
    r_np = r_z.numpy()  # (N, H, D)
    for lag in lags_to_check:
        a = r_np[:, :-lag, :] - r_np[:, :-lag, :].mean(axis=1, keepdims=True)
        b = r_np[:, lag:, :] - r_np[:, lag:, :].mean(axis=1, keepdims=True)
        num = (a * b).sum(axis=1)
        den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1)) + 1e-12
        acf_by_lag[f"lag_{lag}"] = float(np.mean(num / den))

    # Ljung-Box on mean residual trajectory per channel (pooled across first window & channels)
    lb_pvals = []
    lb_qstats = []
    sample_windows = min(N, 16)
    for d in range(D):
        series = r_np[:sample_windows, :, d].reshape(-1)
        if np.std(series) > 1e-8:
            q, p = _ljung_box_on_series(series, lags=min(24, max(1, H // 2)))
            lb_qstats.append(q)
            if not np.isnan(p):
                lb_pvals.append(p)

    # 2. Decoder headroom
    ae_mse = float(F.mse_loss(y_recons, y_trues).item())
    forecast_mse = float(F.mse_loss(y_preds, y_trues).item())
    headroom_ratio = float((forecast_mse - ae_mse) / max(forecast_mse, 1e-12))

    # 3 & 5. Local decoder Jacobian geometry & ReLU hyperplane margin
    dec_weights = _extract_mlp_decoder_weights(encoder)
    jacobian_info: Dict[str, object] = {"available": False}
    margin_info: Dict[str, object] = {"available": False}

    if dec_weights is not None:
        w1_raw, b1_raw, w2_raw, act_name = dec_weights
        w1, b1, w2 = w1_raw.cpu().double(), b1_raw.cpu().double(), w2_raw.cpu().double()
        z_flat = z_preds.reshape(-1, D).double()
        r_flat = r_z.reshape(-1, D).double()
        n_pts = min(max_jacobian_samples, z_flat.shape[0])
        sample_idx = torch.linspace(0, z_flat.shape[0] - 1, steps=n_pts).long()
        z_sub = z_flat[sample_idx]
        r_sub = r_flat[sample_idx]

        # ReLU hyperplane distances (for ReLU) + universal local Jacobian jump metric at radius delta
        row_norms = torch.linalg.norm(w1, dim=1).clamp_min(1e-12)  # (d_ff,)
        pre_act = z_sub @ w1.T + b1.unsqueeze(0)  # (n_pts, d_ff)
        dists = pre_act.abs() / row_norms.unsqueeze(0)  # (n_pts, d_ff)
        min_dists = dists.min(dim=1).values  # (n_pts,)
        trust_radius_l2 = float(delta * np.sqrt(D))

        # Per-point exact Jacobian J_t = w2 @ diag(sigma'(pre_act)) @ w1
        # plus relative Jacobian jump ||J(z + delta*u) - J(z)||_F / ||J(z)||_F
        gen = torch.Generator().manual_seed(0)
        rand_u = (torch.rand(z_sub.shape, generator=gen, dtype=torch.float64) * 2.0 - 1.0)
        pre_act_pert = (z_sub + delta * rand_u) @ w1.T + b1.unsqueeze(0)

        kappas = []
        ranks = []
        row_ratios = []
        jac_jumps = []
        for idx_pt in range(n_pts):
            deriv = _activation_derivative(pre_act[idx_pt], act_name)
            J = (w2 * deriv.unsqueeze(0)) @ w1  # (C, D)

            deriv_p = _activation_derivative(pre_act_pert[idx_pt], act_name)
            J_p = (w2 * deriv_p.unsqueeze(0)) @ w1
            j_norm = float(torch.linalg.norm(J, ord="fro").item())
            if j_norm > 1e-12:
                jac_jumps.append(float(torch.linalg.norm(J_p - J, ord="fro").item() / j_norm))

            _, sv, vh = torch.linalg.svd(J, full_matrices=False)
            tol = max(C, D) * 1e-6 * (sv[0].item() if sv.numel() > 0 else 1.0)
            eff_r = int((sv > tol).sum().item())
            ranks.append(eff_r)
            if eff_r >= 2:
                kappas.append(float((sv[0] / sv[eff_r - 1]).item()))
            elif eff_r == 1:
                kappas.append(1.0)
            r_vec = r_sub[idx_pt]
            r_norm2 = float(torch.dot(r_vec, r_vec).item())
            if r_norm2 > 1e-12 and eff_r > 0:
                v_active = vh[:eff_r, :]  # (eff_r, D)
                proj = v_active @ r_vec
                row_ratios.append(float(torch.dot(proj, proj).item() / r_norm2))

        margin_info = {
            "available": True,
            "decoder_activation": act_name,
            "trust_radius_l2": trust_radius_l2,
            "median_hyperplane_dist": float(min_dists.median().item()),
            "p10_hyperplane_dist": float(torch.quantile(min_dists, 0.10).item()),
            "frac_strictly_inside_linear_region": (
                float((min_dists > trust_radius_l2).float().mean().item()) if act_name == "relu" else None
            ),
            "mean_rel_jacobian_jump_at_delta": float(np.mean(jac_jumps)) if jac_jumps else float("nan"),
            "p90_rel_jacobian_jump_at_delta": float(np.percentile(jac_jumps, 90)) if jac_jumps else float("nan"),
        }

        jacobian_info = {
            "available": True,
            "decoder_activation": act_name,
            "obs_dim_C": int(C),
            "latent_dim_D": int(D),
            "regime": "expansion (D > C)" if D > C else ("compression (D < C)" if D < C else "equal (D == C)"),
            "mean_jacobian_rank": float(np.mean(ranks)) if ranks else 0.0,
            "mean_nullspace_dim": float(D - np.mean(ranks)) if ranks else float(D),
            "median_condition_number": float(np.median(kappas)) if kappas else float("nan"),
            "p90_condition_number": float(np.percentile(kappas, 90)) if kappas else float("nan"),
            "mean_row_space_signal_ratio": float(np.mean(row_ratios)) if row_ratios else float("nan"),
        }

    # 4. Latent scale & sparsity profile
    z_true_std = z_trues.reshape(-1, D).std(dim=0)
    active_mask = z_true_std > 1e-6
    active_stds = z_true_std[active_mask]
    scale_info = {
        "latent_dim_D": int(D),
        "dead_channel_count": int((~active_mask).sum().item()),
        "dead_channel_frac": float((~active_mask).float().mean().item()),
        "active_std_min": float(active_stds.min().item()) if active_stds.numel() > 0 else 0.0,
        "active_std_median": float(active_stds.median().item()) if active_stds.numel() > 0 else 0.0,
        "active_std_max": float(active_stds.max().item()) if active_stds.numel() > 0 else 0.0,
        "active_std_max_min_ratio": (
            float((active_stds.max() / active_stds.min().clamp_min(1e-12)).item())
            if active_stds.numel() > 0
            else float("nan")
        ),
        "z_true_frac_zero": float((z_trues <= 1e-8).float().mean().item()),
        "z_pred_frac_negative": float((z_preds < 0.0).float().mean().item()),
    }

    geom = compute_latent_geometry(z_preds, z_trues)

    return {
        "samples_analyzed": int(N),
        "pred_len": int(pred_len),
        "delta": float(delta),
        "gate1_residual_structure": {
            "acf_by_lag": acf_by_lag,
            "ljung_box_mean_Q": float(np.mean(lb_qstats)) if lb_qstats else 0.0,
            "ljung_box_median_p": float(np.median(lb_pvals)) if lb_pvals else float("nan"),
            "ljung_box_frac_p_lt_0_05": float(np.mean(np.array(lb_pvals) < 0.05)) if lb_pvals else float("nan"),
        },
        "gate2_decoder_headroom": {
            "ae_recon_mse": ae_mse,
            "frozen_forecast_mse": forecast_mse,
            "headroom_ratio": headroom_ratio,
        },
        "gate3_jacobian_geometry": jacobian_info,
        "gate4_latent_scale_sparsity": scale_info,
        "gate5_relu_hyperplane_margin": margin_info,
        "baseline_latent_geometry": geom,
    }
