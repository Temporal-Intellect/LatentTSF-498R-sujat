"""
Controlled Causal Ablation: Smooth-Activation AutoEncoder (ReLU vs. GELU vs. SiLU)
for Principled Latent-AdaY on ETTh1 + DLinear (pred_len=336).

Tests the causal hypothesis from Phase A:
  Does replacing ReLU with smooth C^infty activations (GELU / SiLU) in the Stage-1
  AutoEncoder eliminate decoder Jacobian kinks, reduce the Gate-5 relative Jacobian
  jump ||J(z + delta*u) - J(z)||_F / ||J(z)||_F, and prevent Latent-AdaY's
  monotonic MSE blowup across delta in {0.02, 0.05, 0.10, 0.20}?

Outputs written to /kaggle/working/:
  - smooth_ae_ablation.csv
  - smooth_ae_summary.txt
  - diag_MLP.json, diag_MLP_GELU.json, diag_MLP_SILU.json
  - smooth_ae_status.txt
"""

import copy
import csv
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

STAGE2_EPOCHS = globals().get("STAGE2_EPOCHS", 30)
DATASET_INPUT_SLUG = globals().get("DATASET_INPUT_SLUG", "latenttsf-aday-code")
LATENT_OBS_WEIGHT = float(globals().get("LATENT_OBS_WEIGHT", 1.0))
LATENT_LAMBDA_Z = float(globals().get("LATENT_LAMBDA_Z", 0.1))
AE_TYPES = globals().get("AE_TYPES", ["MLP", "MLP_GELU", "MLP_SILU"])
PRED_LEN = 336

WORK_ROOT = Path("/kaggle/working")
REPO_DIR = Path("/tmp/LatentTSF")


def run_subproc(cmd, cwd=None):
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=cwd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (exit {res.returncode}): {' '.join(cmd)}")


def locate_input_repo() -> Path:
    candidates = [
        Path(f"/kaggle/input/{DATASET_INPUT_SLUG}/repo"),
        Path(f"/kaggle/input/{DATASET_INPUT_SLUG}"),
    ]
    for c in candidates:
        if (c / "latent_adapter.py").exists():
            return c
    for p in Path("/kaggle/input").rglob("latent_adapter.py"):
        return p.parent
    raise FileNotFoundError("Could not locate mounted LatentTSF repo under /kaggle/input")


def train_stage1_ae(ae_type: str, device) -> tuple[str, float, float]:
    """
    Trains Stage-1 AutoEncoder (ReLU / GELU / SiLU) on ETTh1 under identical
    hyperparameters (seq_len=24, d_model=32, d_ff=64, bs=32, lr=5e-4, MAE loss,
    seed=42, max_epochs=100, patience=15) and saves checkpoint.pth.
    """
    import numpy as np
    import torch
    import torch.nn as nn

    from my_AE import get_autoencoder
    from my_utils import get_data, set_seed

    set_seed(42)
    ae_args = SimpleNamespace(
        task_name="long_term_forecast",
        data="ETTh1",
        root_path="./dataset/ETT-small/",
        data_path="ETTh1.csv",
        features="M",
        target="OT",
        freq="h",
        embed="timeF",
        seasonal_patterns="Monthly",
        seq_len=24,
        label_len=0,
        pred_len=24,
        step=1,
        batch_size=32,
        num_workers=2,
        augmentation_ratio=0,
        enc_in=7,
        dec_in=7,
        c_out=7,
        d_model=32,
        d_ff=64,
        ae_type=ae_type,
    )

    _, tr_loader = get_data(ae_args, flag="train")
    _, va_loader = get_data(ae_args, flag="val")
    _, te_loader = get_data(ae_args, flag="test")

    ae = get_autoencoder(ae_args).float().to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=5e-4)
    l1 = nn.L1Loss()
    l2 = nn.MSELoss()

    best_val = float("inf")
    best_state = copy.deepcopy(ae.state_dict())
    patience_cnt = 0
    max_epochs = 100
    patience = 15
    t0 = time.time()

    for ep in range(max_epochs):
        ae.train()
        for bx, _, _, _ in tr_loader:
            bx = bx.float().to(device)
            opt.zero_grad(set_to_none=True)
            loss = l1(ae(bx), bx)
            loss.backward()
            opt.step()

        ae.eval()
        val_losses = []
        with torch.no_grad():
            for bx, _, _, _ in va_loader:
                bx = bx.float().to(device)
                val_losses.append(l1(ae(bx), bx).item())
        val_avg = float(np.mean(val_losses))
        if val_avg < best_val - 1e-6:
            best_val = val_avg
            best_state = copy.deepcopy(ae.state_dict())
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                break

    ae.load_state_dict(best_state)
    ae.eval()
    te_mse, te_mae = [], []
    with torch.no_grad():
        for bx, _, _, _ in te_loader:
            bx = bx.float().to(device)
            out = ae(bx)
            te_mse.append(l2(out, bx).item())
            te_mae.append(l1(out, bx).item())

    ae_test_mse = float(np.mean(te_mse))
    ae_test_mae = float(np.mean(te_mae))

    ckpt_dir = REPO_DIR / "checkpoints" / f"SmoothAblation_{ae_type}_ETTh1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = str(ckpt_dir / "checkpoint.pth")
    torch.save(ae.state_dict(), ckpt_path)
    print(
        f"[Stage-1 AE {ae_type:8s}] epochs={ep + 1:3d} ({time.time() - t0:.1f}s) | "
        f"Test Recon MSE={ae_test_mse:.6f}, MAE={ae_test_mae:.6f}",
        flush=True,
    )
    return ckpt_path, ae_test_mse, ae_test_mae


def build_ablation_configs():
    base = dict(
        adapter_type="latent_aday",
        adapter_form="mul",
        adapter_delta=0.1,
        adapter_rank=32,
        adapter_temporal_hidden=64,
        adapter_dropout=0.0,
        adapter_relu_clamp=False,
        obs_weight=LATENT_OBS_WEIGHT,
        lambda_z=LATENT_LAMBDA_Z,
        adapter_latent_mse_weight=1.0,
        adapter_latent_cos_weight=1.0,
        adapter_lr=3e-4,
        adapter_epochs=15,
        adapter_patience=4,
        adapter_grad_clip=1.0,
        adapter_train_split="val",
        online_lr=2e-4,
        online_grad_clip=1.0,
        online_from_scratch=False,
        control_mode="none",
    )

    def cfg(name, **overrides):
        d = dict(base)
        d.update(overrides)
        d["name"] = name
        return d

    return [
        # Multiplicative delta sweep (offline val + online)
        cfg("Latent_mul_d0.02", adapter_form="mul", adapter_delta=0.02),
        cfg("Latent_mul_d0.05", adapter_form="mul", adapter_delta=0.05),
        cfg("Latent_mul_d0.10", adapter_form="mul", adapter_delta=0.10),
        cfg("Latent_mul_d0.20", adapter_form="mul", adapter_delta=0.20),
        # sigma_Z-scaled additive delta sweep (critical for signed GELU/SiLU latents!)
        cfg("Latent_addScaled_d0.02", adapter_form="add_scaled", adapter_delta=0.02),
        cfg("Latent_addScaled_d0.05", adapter_form="add_scaled", adapter_delta=0.05),
        cfg("Latent_addScaled_d0.10", adapter_form="add_scaled", adapter_delta=0.10),
        cfg("Latent_addScaled_d0.20", adapter_form="add_scaled", adapter_delta=0.20),
        # Pure online-from-scratch (isolates online Jacobian stability without offline val overfitting)
        cfg("Latent_scratch_mul_d0.10", adapter_form="mul", adapter_delta=0.10, adapter_epochs=0, online_from_scratch=True),
        cfg("Latent_scratch_addScaled_d0.10", adapter_form="add_scaled", adapter_delta=0.10, adapter_epochs=0, online_from_scratch=True),
        # Per-AE Observation-space baseline (always pure obs MSE)
        cfg("ObsAdaY_add_d0.10", adapter_type="obs_aday", adapter_form="add", adapter_delta=0.10, obs_weight=1.0, lambda_z=0.0),
    ]


def main():
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    src_repo = locate_input_repo()
    print(f"Found mounted repo at: {src_repo}", flush=True)
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    shutil.copytree(src_repo, REPO_DIR)
    os.chdir(REPO_DIR)
    sys.path.insert(0, str(REPO_DIR))

    import torch
    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}", flush=True)
    gpu_type_arg = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

    # Install lightweight missing TSLib deps
    run_subproc(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "einops", "reformer-pytorch", "local-attention", "PyWavelets",
            "sktime", "datasets", "huggingface_hub", "patool", "wandb",
        ]
    )

    # 1. Run full unit suite (now 10 tests, including smooth AE analytical Jacobian parity!)
    run_subproc([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=REPO_DIR)

    # 2. Download ETTh1 once
    run_subproc(
        [
            sys.executable, "-c",
            'from download_datasets import download_and_save; download_and_save("ETTh1", "./dataset/ETT-small/ETTh1.csv")',
        ],
        cwd=REPO_DIR,
    )

    from torch.utils.data import DataLoader
    from kaggle_runner.run_sweep_phase_a import run_single_config_in_process
    from latent_adapter import run_pre_diagnostics
    from my_AE import get_autoencoder
    from my_train_adapter import (
        build_cached_loader,
        evaluate_split,
        freeze_module,
        load_state_dict_flexible,
    )
    from my_utils import get_data, model_dict, set_seed

    all_rows = []
    arm_summaries = []
    configs = build_ablation_configs()

    for ae_type in AE_TYPES:
        print(f"\n================ SMOOTH-AE ARM: {ae_type} (ETTh1 + DLinear, pl={PRED_LEN}) ================", flush=True)

        # Stage 1: Train controlled AE (ReLU / GELU / SiLU) under identical recipe
        ae_path, ae_test_mse, ae_test_mae = train_stage1_ae(ae_type, device)

        # Stage 2: Train DLinear on frozen AE
        run_subproc(
            [
                sys.executable, "-u", "my_train.py",
                "--gpu_type", gpu_type_arg,
                "--task_name", "long_term_forecast",
                "--is_training", "1",
                "--model_id", f"Smooth_{ae_type}_DLinear_ETTh1_pl{PRED_LEN}",
                "--model", "DLinear",
                "--data", "ETTh1",
                "--root_path", "./dataset/ETT-small/",
                "--data_path", "ETTh1.csv",
                "--features", "M",
                "--use_norm", "1",
                "--seq_len", "720",
                "--label_len", "0",
                "--pred_len", str(PRED_LEN),
                "--step", "1",
                "--enc_in", "7", "--dec_in", "7", "--c_out", "7",
                "--d_model", "32", "--d_ff", "64",
                "--e_layers", "2", "--d_layers", "1", "--n_heads", "4", "--dropout", "0.1",
                "--train_epochs", str(STAGE2_EPOCHS),
                "--batch_size", "256",
                "--learning_rate", "0.0003",
                "--patience", "5",
                "--seed", "42",
                "--use_lradj", "1", "--lradj", "cosine",
                "--use_latent", "--encoder_type", "AE", "--ae_type", ae_type, "--ae_loss", "MAE",
                "--autoencoder_path", ae_path,
                "--load_pretrained_ae", "1",
                "--freeze_encoder", "--freeze_decoder",
                "--mse_weight", "10.0", "--cosine_weight", "15.0",
                "--perceptual_weight", "0.0", "--reconstruction_weight", "0.0",
                "--num_workers", "2",
                "--des", f"Smooth{ae_type}", "--itr", "1",
                "--result_csv", "stage2_smooth_ae.csv",
                "--result_txt", "result/stage2_smooth_ae.txt",
            ],
            cwd=REPO_DIR,
        )

        ckpts = sorted(
            glob.glob(f"./checkpoints/LatentV20_AE_MAE_long_term_forecast_Smooth_{ae_type}_DLinear_ETTh1_pl{PRED_LEN}_*/checkpoint.pth"),
            key=os.path.getmtime,
        )
        assert ckpts, f"Stage-2 checkpoint missing for ae_type={ae_type}"
        fc_ckpt = ckpts[-1]

        # Load frozen AE & frozen Stage-2 DLinear in-process
        set_seed(42)
        loader_args = SimpleNamespace(
            task_name="long_term_forecast",
            data="ETTh1",
            root_path="./dataset/ETT-small/",
            data_path="ETTh1.csv",
            features="M",
            target="OT",
            freq="h",
            embed="timeF",
            seasonal_patterns="Monthly",
            seq_len=720,
            label_len=0,
            pred_len=PRED_LEN,
            step=1,
            batch_size=256,
            num_workers=2,
            augmentation_ratio=0,
            enc_in=7, dec_in=7, c_out=7,
            d_model=32, d_ff=64, moving_avg=25,
            ae_type=ae_type, encoder_type="AE",
        )
        train_data, train_loader = get_data(loader_args, flag="train")
        val_data, val_loader = get_data(loader_args, flag="val")
        test_data, test_loader = get_data(loader_args, flag="test")

        encoder = get_autoencoder(loader_args).float().to(device)
        load_state_dict_flexible(encoder, ae_path, device)
        freeze_module(encoder)

        fc_args = copy.copy(loader_args)
        fc_args.enc_in = fc_args.dec_in = fc_args.c_out = 32
        forecaster = model_dict["DLinear"].Model(fc_args).float().to(device)
        load_state_dict_flexible(forecaster, fc_ckpt, device)
        freeze_module(forecaster)

        # Pre-diagnostics (captures exact Jacobian jump at delta=0.1, condition number, dead channels)
        diag = run_pre_diagnostics(
            encoder=encoder,
            forecaster=forecaster,
            data_loader=val_loader,
            device=device,
            pred_len=PRED_LEN,
            delta=0.1,
            max_batches=16,
        )
        (WORK_ROOT / f"diag_{ae_type}.json").write_text(json.dumps(diag, indent=2))
        jac_jump = diag["gate5_relu_hyperplane_margin"]["mean_rel_jacobian_jump_at_delta"]
        kappa = diag["gate3_jacobian_geometry"]["median_condition_number"]
        dead_ch = diag["gate4_latent_scale_sparsity"]["dead_channel_count"]
        print(
            f"[Diag {ae_type:8s}] kappa={kappa:.3f} | rel_jac_jump@0.1={jac_jump:.4f} | "
            f"dead_ch={dead_ch} | row_ratio={diag['gate3_jacobian_geometry']['mean_row_space_signal_ratio']:.3f}",
            flush=True,
        )

        # Cache train / val / test sequentially ONCE
        val_seq_loader = DataLoader(val_data, batch_size=256, shuffle=False, drop_last=False, num_workers=0)
        cached_tr_loader, z_std_train = build_cached_loader(encoder, forecaster, train_loader, loader_args, device, shuffle=False)
        cached_va_loader, z_std_val = build_cached_loader(encoder, forecaster, val_seq_loader, loader_args, device, shuffle=False)
        cached_te_loader, _ = build_cached_loader(encoder, forecaster, test_loader, loader_args, device, shuffle=False)

        train_tensors = cached_tr_loader.dataset.tensors
        val_tensors = cached_va_loader.dataset.tensors
        test_tensors = cached_te_loader.dataset.tensors

        n_val = val_tensors[0].shape[0]
        split_idx = max(1, int(0.8 * n_val))
        val_tr_tensors = tuple(t[:split_idx] for t in val_tensors)
        val_es_tensors = tuple(t[split_idx:] for t in val_tensors)

        base_test = evaluate_split(
            encoder, forecaster, cached_te_loader, loader_args, device, adapter=None, cached=True
        )
        print(
            f"[Base {ae_type:8s}] Test Obs MSE={base_test['obs_mse']:.6f} | MAE={base_test['obs_mae']:.6f} "
            f"| LatMSE={base_test['latent_mse']:.6f} | TTC={base_test['ttc_pred']:.5f}",
            flush=True,
        )
        arm_summaries.append(
            dict(
                ae_type=ae_type,
                ae_test_mse=ae_test_mse,
                ae_test_mae=ae_test_mae,
                base_obs_mse=base_test["obs_mse"],
                base_obs_mae=base_test["obs_mae"],
                base_ttc=base_test["ttc_pred"],
                kappa=kappa,
                jac_jump=jac_jump,
                dead_ch=dead_ch,
            )
        )

        for cfg in configs:
            row = run_single_config_in_process(
                cfg=cfg,
                pred_len=PRED_LEN,
                encoder=encoder,
                forecaster=forecaster,
                device=device,
                train_tensors=train_tensors,
                val_tensors=val_tensors,
                val_tr_tensors=val_tr_tensors,
                val_es_tensors=val_es_tensors,
                test_tensors=test_tensors,
                z_std_train=z_std_train,
                z_std_val=z_std_val,
                base_test=base_test,
            )
            row["ae_type"] = ae_type
            row["ae_test_mse"] = ae_test_mse
            row["kappa"] = kappa
            row["rel_jac_jump_0.1"] = jac_jump
            all_rows.append(row)

    # Write consolidated CSV & summary
    csv_path = WORK_ROOT / "smooth_ae_ablation.csv"
    fieldnames = ["ae_type", "ae_test_mse", "kappa", "rel_jac_jump_0.1"] + [
        k for k in all_rows[0].keys() if k not in ("ae_type", "ae_test_mse", "kappa", "rel_jac_jump_0.1")
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    lines = [
        f"=== SMOOTH-AE CONTROLLED ABLATION (ETTh1 + DLinear, pred_len=336 | obs_weight={LATENT_OBS_WEIGHT}, lambda_z={LATENT_LAMBDA_Z}) ===",
        "",
    ]
    for s in arm_summaries:
        lines.append(
            f"--- {s['ae_type']:8s} | AE Recon MSE={s['ae_test_mse']:.5f} | Base MSE={s['base_obs_mse']:.5f} MAE={s['base_obs_mae']:.5f} "
            f"| kappa={s['kappa']:.2f} | rel_jac_jump@0.1={s['jac_jump']:.4f} | dead_ch={s['dead_ch']} ---"
        )
        sub = [r for r in all_rows if r["ae_type"] == s["ae_type"]]
        for r in sub:
            lines.append(
                f"  {r['name']:32s} | Off: {r['off_obs_mse']:.5f} ({r['off_dmse_pct']:+6.2f}%) | "
                f"On: {r['on_obs_mse']:.5f} ({r['on_dmse_pct']:+6.2f}%) MAE={r['on_obs_mae']:.5f} ({r['on_dmae_pct']:+6.2f}%) | "
                f"LatMSE={r['on_latent_mse']:.5f} TTC={r['on_ttc']:.5f}"
            )
        lines.append("")

    summary_txt = "\n".join(lines)
    (WORK_ROOT / "smooth_ae_summary.txt").write_text(summary_txt)
    print("\n" + summary_txt, flush=True)

    (WORK_ROOT / "smooth_ae_status.txt").write_text("SMOOTH_AE_ABLATION_COMPLETE\n")
    print("=== SMOOTH-AE ABLATION COMPLETED SUCCESSFULLY ===", flush=True)


if __name__ == "__main__":
    main()
