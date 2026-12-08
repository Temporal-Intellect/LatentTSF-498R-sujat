"""
Unit and synthetic end-to-end verification tests for Principled Latent-AdaY
(Factorized, Multiplicative, with L_Hybrid) and supporting utilities.

Runnable with stdlib unittest (no pytest or external datasets required):
    python -m unittest discover -s tests -v
"""

import os
import sys
import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Ensure repo root is importable regardless of working directory
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from latent_adapter import (
    DelayedOnlineQueue,
    FactorizedLatentAdaY,
    FactorizedLatentToObsAdaY,
    FactorizedObsAdaY,
    HybridLatentAdapterLoss,
    compute_effective_rank,
    compute_latent_geometry,
    compute_ttc,
    count_parameters,
    run_pre_diagnostics,
)
from models import DLinear


class ToyMLPAutoEncoder(nn.Module):
    """Mirrors my_AE.AutoEncoder (2-layer ReLU MLP encoder/decoder) without wandb import."""

    def __init__(self, enc_in: int, d_model: int, d_ff: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(enc_in, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, enc_in),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)


class TestFactorizedLatentAdaY(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_shapes_and_param_budget(self):
        configs = [
            # (pred_len, d_model, rank, temporal_hidden)
            (96, 32, 32, 64),    # ETTh1 (D > C)
            (336, 64, 32, 64),   # Weather (D > C)
            (720, 512, 64, 64),  # Electricity / Traffic worst-case dimensions
        ]
        for H, D, r, h_mid in configs:
            adapter = FactorizedLatentAdaY(
                pred_len=H, d_model=D, delta=0.1, rank=r, temporal_hidden=h_mid, form="mul"
            )
            z = torch.rand(4, H, D)
            out = adapter(z)
            self.assertEqual(out.shape, (4, H, D))
            n_params = count_parameters(adapter)
            # Must stay orders of magnitude below flattened PostProcessingNet (~378M at 720x512)
            self.assertLess(n_params, 500_000, f"Too many params ({n_params}) for H={H}, D={D}")

    def test_exact_identity_init(self):
        z = torch.randn(3, 96, 32)
        for form in ("mul", "add_scaled", "add"):
            adapter = FactorizedLatentAdaY(pred_len=96, d_model=32, delta=0.1, form=form)
            out = adapter(z)
            self.assertTrue(
                torch.allclose(out, z, atol=1e-6),
                f"Step-0 forward for form={form} must be exact identity",
            )

    def test_trust_region_and_orthant_invariants(self):
        delta = 0.1
        adapter = FactorizedLatentAdaY(pred_len=96, d_model=32, delta=delta, form="mul")
        # Randomize output projection to test non-trivial adjustments
        nn.init.normal_(adapter.net.out_proj.weight, std=2.0)
        nn.init.normal_(adapter.net.out_proj.bias, std=2.0)

        z = torch.rand(4, 96, 32) + 0.1  # strictly positive
        # Set 4 dead ReLU channels to exact zero
        z[:, :, :4] = 0.0

        z_tilde = adapter(z)

        # 1. Dead zero channels stay strictly 0
        self.assertTrue(torch.all(z_tilde[:, :, :4] == 0.0))

        # 2. Non-negativity preserved for delta < 1
        self.assertTrue(torch.all(z_tilde >= 0.0))

        # 3. Relative perturbation strictly bounded by delta
        rel_diff = (z_tilde[:, :, 4:] / z[:, :, 4:] - 1.0).abs()
        self.assertLessEqual(float(rel_diff.max().item()), delta + 1e-6)

        # 4. ReLU clamp projection guarantees non-negativity even for negative inputs
        adapter_clamp = FactorizedLatentAdaY(
            pred_len=96, d_model=32, delta=delta, form="add", relu_clamp=True
        )
        nn.init.normal_(adapter_clamp.net.out_proj.weight, std=1.0)
        z_neg = torch.randn(2, 96, 32)
        self.assertTrue(torch.all(adapter_clamp(z_neg) >= 0.0))

    def test_freeze_and_hybrid_gradient_flow(self):
        B, L, H, C, D, D_ff = 4, 96, 24, 7, 32, 64
        ae = ToyMLPAutoEncoder(enc_in=C, d_model=D, d_ff=D_ff)
        dlinear_cfg = SimpleNamespace(
            task_name="long_term_forecast",
            seq_len=L,
            pred_len=H,
            moving_avg=25,
            enc_in=D,
            num_class=1,
        )
        forecaster = DLinear.Model(dlinear_cfg)

        # Freeze AE and Forecaster completely
        for mod in (ae, forecaster):
            for p in mod.parameters():
                p.requires_grad = False
            mod.eval()

        ae_before = [p.detach().clone() for p in ae.parameters()]
        fc_before = [p.detach().clone() for p in forecaster.parameters()]

        x = torch.randn(B, L, C)
        y = torch.randn(B, H, C)

        with torch.no_grad():
            z_x = ae.encode(x)
            z_y = ae.encode(y)
            z_pred = forecaster(z_x, None, None, None)

        # Verify gradient flow for all 3 loss regimes: Pure Obs, Pure Latent, Hybrid
        for obs_w, lam_z, label in [(1.0, 0.0, "obs_only"), (0.0, 1.0, "latent_only"), (1.0, 0.1, "hybrid")]:
            adapter = FactorizedLatentAdaY(pred_len=H, d_model=D, delta=0.1, rank=16, temporal_hidden=16)
            opt = torch.optim.Adam(adapter.parameters(), lr=1e-2)
            loss_fn = HybridLatentAdapterLoss(obs_weight=obs_w, lambda_z=lam_z)

            # Take 2 steps (step 1 wakes zero-init out_proj; step 2 proves gradients flow through entire net)
            for _ in range(2):
                opt.zero_grad()
                z_tilde = adapter(z_pred)
                y_tilde = ae.decode(z_tilde)
                losses = loss_fn(y_tilde, y, z_tilde, z_y)
                losses["total"].backward()
                opt.step()

            # Check adapter received finite non-zero gradients
            has_nonzero_grad = any(
                p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0
                for p in adapter.parameters()
            )
            self.assertTrue(has_nonzero_grad, f"Adapter got no gradients in regime '{label}'")

        # Check frozen AE & Forecaster have zero grads and identical weights
        for p, p0 in zip(ae.parameters(), ae_before):
            self.assertIsNone(p.grad)
            self.assertTrue(torch.equal(p, p0))
        for p, p0 in zip(forecaster.parameters(), fc_before):
            self.assertIsNone(p.grad)
            self.assertTrue(torch.equal(p, p0))

    def test_batch_size_one_online_safe(self):
        adapter = FactorizedLatentAdaY(pred_len=96, d_model=32, delta=0.1)
        z = torch.rand(1, 96, 32)
        for mode_train in (True, False):
            adapter.train(mode_train)
            out = adapter(z)
            self.assertEqual(out.shape, (1, 96, 32))
            self.assertTrue(torch.isfinite(out).all())
            if mode_train:
                out.sum().backward()
                adapter.zero_grad()

    def test_delayed_online_queue_zero_leakage(self):
        for stride in (1, 60):
            pred_len = 96
            q = DelayedOnlineQueue(pred_len=pred_len)
            popped_origins = []
            dummy = torch.zeros(1, pred_len, 4)

            for idx in range(250):
                origin = idx * stride + 720
                q.push(origin, dummy, dummy, dummy, dummy)
                ready = q.pop_ready(origin)
                for rec in ready:
                    # Strict zero-leakage invariant: full horizon must have elapsed
                    self.assertLessEqual(rec.origin_idx + pred_len, origin)
                    popped_origins.append(rec.origin_idx)

            # FIFO order preserved & non-empty releases
            self.assertGreater(len(popped_origins), 0)
            self.assertEqual(popped_origins, sorted(popped_origins))

    def test_synthetic_end_to_end_descent(self):
        """
        Constructs a frozen AE + frozen systematically biased forecaster (10% multiplicative
        shrinkage in latent space) and verifies Principled Latent-AdaY trained with L_Hybrid
        strictly reduces BOTH observation MSE and latent MSE by > 20%.
        """
        torch.manual_seed(123)
        N, H, C, D, D_ff = 64, 24, 7, 32, 64
        ae = ToyMLPAutoEncoder(enc_in=C, d_model=D, d_ff=D_ff)
        for p in ae.parameters():
            p.requires_grad = False
        ae.eval()

        # Ground-truth latents & decoded observations (simulates a trained AE with zero floor)
        x_raw = torch.randn(N, H, C)
        with torch.no_grad():
            z_true = ae.encode(x_raw)
            y_true = ae.decode(z_true)
            # Systematic 10% scale bias in latent forecast (structured residual)
            z_pred = z_true * 0.90
            y_base = ae.decode(z_pred)

        base_obs_mse = torch.mean((y_base - y_true) ** 2).item()
        base_lat_mse = torch.mean((z_pred - z_true) ** 2).item()

        adapter = FactorizedLatentAdaY(pred_len=H, d_model=D, delta=0.2, rank=16, temporal_hidden=16, form="mul")
        loss_fn = HybridLatentAdapterLoss(obs_weight=1.0, lambda_z=0.1)
        opt = torch.optim.Adam(adapter.parameters(), lr=5e-3)

        for _ in range(80):
            opt.zero_grad()
            z_tilde = adapter(z_pred)
            y_tilde = ae.decode(z_tilde)
            loss_dict = loss_fn(y_tilde, y_true, z_tilde, z_true)
            loss_dict["total"].backward()
            opt.step()

        with torch.no_grad():
            z_final = adapter(z_pred)
            y_final = ae.decode(z_final)
            final_obs_mse = torch.mean((y_final - y_true) ** 2).item()
            final_lat_mse = torch.mean((z_final - z_true) ** 2).item()

        self.assertLess(final_obs_mse, 0.80 * base_obs_mse, f"Obs MSE did not drop enough: {final_obs_mse} vs {base_obs_mse}")
        self.assertLess(final_lat_mse, 0.80 * base_lat_mse, f"Latent MSE did not drop enough: {final_lat_mse} vs {base_lat_mse}")

    def test_baseline_adapters_geometry_and_diagnostics(self):
        B, L, H, C, D, D_ff = 8, 48, 24, 7, 32, 64
        obs_ada = FactorizedObsAdaY(pred_len=H, c_out=C, delta=0.1, rank=16, temporal_hidden=16)
        l2o_ada = FactorizedLatentToObsAdaY(pred_len=H, d_model=D, c_out=C, delta=0.1, rank=16, temporal_hidden=16)

        z = torch.rand(B, H, D)
        y = torch.randn(B, H, C)
        self.assertTrue(torch.allclose(obs_ada(y), y, atol=1e-6))
        self.assertTrue(torch.allclose(l2o_ada(z, y), y, atol=1e-6))

        # Latent geometry metrics
        geom = compute_latent_geometry(z, z * 1.05)
        self.assertGreater(geom["ttc_pred"], 0.0)
        self.assertGreater(geom["erank_pred"], 1.0)
        self.assertAlmostEqual(compute_ttc(z), geom["ttc_pred"], places=5)
        self.assertGreater(compute_effective_rank(z), 1.0)

        # Pre-diagnostics on synthetic loader
        ae = ToyMLPAutoEncoder(enc_in=C, d_model=D, d_ff=D_ff)
        dlinear_cfg = SimpleNamespace(
            task_name="long_term_forecast", seq_len=L, pred_len=H, moving_avg=25, enc_in=D, num_class=1
        )
        forecaster = DLinear.Model(dlinear_cfg)
        ds = TensorDataset(
            torch.randn(16, L, C),
            torch.randn(16, H, C),
            torch.zeros(16, L, 4),
            torch.zeros(16, H, 4),
        )
        loader = DataLoader(ds, batch_size=8)
        diag = run_pre_diagnostics(
            encoder=ae,
            forecaster=forecaster,
            data_loader=loader,
            device=torch.device("cpu"),
            pred_len=H,
            delta=0.1,
            max_batches=2,
            max_jacobian_samples=16,
        )
        self.assertTrue(diag["gate3_jacobian_geometry"]["available"])
        self.assertTrue(diag["gate5_relu_hyperplane_margin"]["available"])
        self.assertEqual(diag["gate3_jacobian_geometry"]["regime"], "expansion (D > C)")


if __name__ == "__main__":
    unittest.main()
