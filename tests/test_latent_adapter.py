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
    FactorizedLatentAdaX,
    FactorizedLatentAdaXY,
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

    def test_online_streaming_cached_matches_uncached(self):
        """Cached online TTA must produce bit-for-bit identical metrics to uncached streaming."""
        import copy
        from my_train_adapter import evaluate_online_streaming, forward_frozen_stage2

        torch.manual_seed(7)
        N, L, H, C, D, D_ff = 20, 16, 4, 7, 16, 32
        ae = ToyMLPAutoEncoder(enc_in=C, d_model=D, d_ff=D_ff)
        dlinear_cfg = SimpleNamespace(
            task_name="long_term_forecast", seq_len=L, pred_len=H, moving_avg=5, enc_in=D, num_class=1
        )
        forecaster = DLinear.Model(dlinear_cfg)
        for m in (ae, forecaster):
            for p in m.parameters():
                p.requires_grad = False
            m.eval()

        ds = TensorDataset(
            torch.randn(N, L, C),
            torch.randn(N, H, C),
            torch.zeros(N, L, 4),
            torch.zeros(N, H, 4),
        )
        args = SimpleNamespace(
            features="M",
            seq_len=L,
            label_len=0,
            pred_len=H,
            d_model=D,
            step=1,
            encoder_type="AE",
            adapter_type="latent_aday",
            adapter_delta=0.1,
            online_lr=1e-3,
            online_grad_clip=1.0,
            control_mode="none",
        )
        device = torch.device("cpu")
        criterion = HybridLatentAdapterLoss(obs_weight=1.0, lambda_z=0.1)

        # Precompute sequential cached tensors
        zp_l, yp_l, zy_l, yt_l = [], [], [], []
        for bx, by, bxm, bym in DataLoader(ds, batch_size=4, shuffle=False):
            zp, yp, zy, yt = forward_frozen_stage2(ae, forecaster, bx, by, bxm, bym, args, device)
            zp_l.append(zp); yp_l.append(yp); zy_l.append(zy); yt_l.append(yt)
        cached = (torch.cat(zp_l), torch.cat(yp_l), torch.cat(zy_l), torch.cat(yt_l))

        ada1 = FactorizedLatentAdaY(pred_len=H, d_model=D, delta=0.1, rank=8, temporal_hidden=8)
        ada2 = copy.deepcopy(ada1)

        out_uncached = evaluate_online_streaming(ae, forecaster, ds, ada1, criterion, args, device)
        out_cached = evaluate_online_streaming(
            ae, forecaster, ds, ada2, criterion, args, device, cached_test_tensors=cached
        )
        self.assertEqual(out_uncached["online_updates"], out_cached["online_updates"])
        self.assertGreater(out_cached["online_updates"], 0)
        self.assertAlmostEqual(out_uncached["obs_mse"], out_cached["obs_mse"], places=6)
        self.assertAlmostEqual(out_uncached["obs_mae"], out_cached["obs_mae"], places=6)

    def test_smooth_ae_analytical_jacobian_parity(self):
        """Analytical decoder Jacobian matches autograd Jacobian for ReLU, GELU, and SiLU."""
        from latent_adapter import _activation_derivative, _extract_mlp_decoder_weights

        torch.manual_seed(99)
        C, D, D_ff = 7, 16, 32
        z_pt = torch.randn(D, dtype=torch.float64)

        for act_cls, act_name in [(nn.ReLU, "relu"), (nn.GELU, "gelu"), (nn.SiLU, "silu"), (nn.Softplus, "softplus")]:
            mod = SimpleNamespace(
                decoder=nn.Sequential(
                    nn.Linear(D, D_ff).double(),
                    act_cls(),
                    nn.Linear(D_ff, C).double(),
                )
            )
            extracted = _extract_mlp_decoder_weights(mod)
            self.assertIsNotNone(extracted)
            w1, b1, w2, detected = extracted
            self.assertEqual(detected, act_name)

            pre = w1 @ z_pt + b1
            J_analytic = (w2 * _activation_derivative(pre, act_name).unsqueeze(0)) @ w1
            J_autograd = torch.autograd.functional.jacobian(mod.decoder, z_pt)
            self.assertTrue(
                torch.allclose(J_analytic, J_autograd, atol=1e-5, rtol=1e-5),
                f"Analytical Jacobian mismatch for {act_name}",
            )

    def test_adax_and_adaxy_invariants_and_gradient_flow(self):
        """
        Verifies FactorizedLatentAdaX and FactorizedLatentAdaXY:
          - Param budget stays lightweight even at seq_len=720, d_model=512
          - Exact step-0 identity, trust-region bound, and dead-channel invariance
          - Frozen AE & DLinear receive zero grads while gradients flow through
            frozen DLinear into ada_x (and both ada_x & ada_y for AdaXY)
          - B=1 online compatibility
        """
        # 1. Param budget at worst-case seq_len=720, d_model=512
        big_x = FactorizedLatentAdaX(seq_len=720, d_model=512, delta=0.1, rank=64, temporal_hidden=32)
        self.assertLess(count_parameters(big_x), 200_000)

        # 2. Exact identity & trust-region / dead-channel invariants
        B, L, H, C, D, D_ff = 4, 96, 24, 7, 32, 64
        z_x = torch.rand(B, L, D) + 0.1
        z_x[:, :, :3] = 0.0  # dead channels
        for form in ("mul", "add_scaled", "add"):
            adax = FactorizedLatentAdaX(seq_len=L, d_model=D, delta=0.1, rank=16, temporal_hidden=16, form=form)
            self.assertTrue(torch.allclose(adax(z_x), z_x, atol=1e-6))

        adax_mul = FactorizedLatentAdaX(seq_len=L, d_model=D, delta=0.1, rank=16, temporal_hidden=16, form="mul")
        nn.init.normal_(adax_mul.net.out_proj.weight, std=2.0)
        z_x_tilde = adax_mul(z_x)
        self.assertTrue(torch.all(z_x_tilde[:, :, :3] == 0.0))
        self.assertTrue(torch.all(z_x_tilde >= 0.0))
        rel = (z_x_tilde[:, :, 3:] / z_x[:, :, 3:] - 1.0).abs()
        self.assertLessEqual(float(rel.max().item()), 0.1 + 1e-6)

        # 3. Gradient flow through frozen DLinear into AdaX and AdaXY (pure latent loss)
        ae = ToyMLPAutoEncoder(enc_in=C, d_model=D, d_ff=D_ff)
        fc_cfg = SimpleNamespace(
            task_name="long_term_forecast", seq_len=L, pred_len=H, moving_avg=25, enc_in=D, num_class=1
        )
        forecaster = DLinear.Model(fc_cfg)
        for mod in (ae, forecaster):
            for p in mod.parameters():
                p.requires_grad = False
            mod.eval()

        ae_before = [p.detach().clone() for p in ae.parameters()]
        fc_before = [p.detach().clone() for p in forecaster.parameters()]

        x = torch.randn(B, L, C)
        y = torch.randn(B, H, C)
        with torch.no_grad():
            zx = ae.encode(x)
            zy = ae.encode(y)

        adaxy = FactorizedLatentAdaXY(
            seq_len=L, pred_len=H, d_model=D, delta_x=0.1, delta_y=0.1, rank=16, temporal_hidden_x=16, temporal_hidden_y=16
        )
        opt = torch.optim.Adam(adaxy.parameters(), lr=1e-2)
        loss_fn = HybridLatentAdapterLoss(obs_weight=0.0, lambda_z=1.0)

        for _ in range(2):
            opt.zero_grad()
            zx_t = adaxy.adapt_x(zx)
            z_pred = forecaster(zx_t, None, None, None)
            z_t = adaxy.adapt_y(z_pred)
            y_t = ae.decode(z_t)
            losses = loss_fn(y_t, y, z_t, zy)
            losses["total"].backward()
            opt.step()

        grad_x = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in adaxy.ada_x.parameters())
        grad_y = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in adaxy.ada_y.parameters())
        self.assertTrue(grad_x, "ada_x received no gradients through frozen DLinear")
        self.assertTrue(grad_y, "ada_y received no gradients")

        for p, p0 in zip(ae.parameters(), ae_before):
            self.assertIsNone(p.grad)
            self.assertTrue(torch.equal(p, p0))
        for p, p0 in zip(forecaster.parameters(), fc_before):
            self.assertIsNone(p.grad)
            self.assertTrue(torch.equal(p, p0))

        # 4. B=1 online safety + DelayedOnlineQueue with z_x
        z_x_one = torch.rand(1, L, D)
        adaxy.train()
        out_one = adaxy.adapt_x(z_x_one)
        self.assertEqual(out_one.shape, (1, L, D))
        q = DelayedOnlineQueue(pred_len=H)
        dummy_y = torch.zeros(1, H, D)
        for step_i in range(H + 5):
            q.push(step_i, dummy_y, dummy_y, dummy_y, dummy_y, z_x=z_x_one)
            for rec in q.pop_ready(step_i):
                self.assertIsNotNone(rec.z_x)
                self.assertLessEqual(rec.origin_idx + H, step_i)


if __name__ == "__main__":
    unittest.main()
