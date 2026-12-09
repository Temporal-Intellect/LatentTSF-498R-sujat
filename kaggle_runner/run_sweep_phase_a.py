"""
Phase A — Focused Hyperparameter & Horizon Tuning Sweep on Kaggle.

Scope:
  - Dataset: ETTh1 (C=7 -> D=32, expansion D > C)
  - Backbone: DLinear (frozen Stage-2 LatentTSF)
  - Horizons: pred_len in {96, 336}

Key speed optimization:
  Stage-1 AE and Stage-2 Forecaster are frozen, so train/val/test latent tensors
  are precomputed ONCE per horizon and reused in-process across all Stage-3
  configs (both offline training and bit-for-bit identical cached online TTA).

Outputs written to /kaggle/working/:
  - phase_a_sweep.csv
  - phase_a_summary.txt
  - diagnostics_pl96.json, diagnostics_pl336.json
  - phase_a_status.txt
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
HORIZONS = globals().get("HORIZONS", [96, 336])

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


def build_phase_a_configs():
    """
    17 focused configs per horizon covering:
      - Offline split: train vs val
      - Online LR: 5e-5, 2e-4, 1e-3 (with grad_clip=1.0) + online-from-scratch
      - Trust-region delta: 0.02, 0.05, 0.1, 0.2
      - Parameterization: mul vs add_scaled
      - Loss ablation: Hybrid (lz=0.1, 0.5), PureObs (lz=0), PureLatent (ow=0, lz=1)
      - Fair capacity-matched baselines: Obs-AdaY & Latent->Obs-AdaY (at olr=2e-4 & 1e-3)
    """
    base = dict(
        adapter_type="latent_aday",
        adapter_form="mul",
        adapter_delta=0.1,
        adapter_rank=32,
        adapter_temporal_hidden=64,
        adapter_dropout=0.0,
        adapter_relu_clamp=False,
        obs_weight=1.0,
        lambda_z=0.1,
        adapter_latent_mse_weight=1.0,
        adapter_latent_cos_weight=1.0,
        adapter_lr=3e-4,
        adapter_epochs=25,
        adapter_patience=5,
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
        # 1. Anchor & Split comparison (val vs train)
        cfg("Latent_Hybrid_lz0.1_d0.1_val_olr2e-4"),
        cfg("Latent_Hybrid_lz0.1_d0.1_train_olr2e-4", adapter_train_split="train"),
        # 2. Online LR sweep + pure online-from-scratch
        cfg("Latent_Hybrid_lz0.1_d0.1_val_olr5e-5", online_lr=5e-5),
        cfg("Latent_Hybrid_lz0.1_d0.1_val_olr1e-3", online_lr=1e-3),
        cfg("Latent_Hybrid_lz0.1_d0.1_scratch_olr2e-4", adapter_epochs=0, online_from_scratch=True, online_lr=2e-4),
        cfg("Latent_Hybrid_lz0.1_d0.1_scratch_olr1e-3", adapter_epochs=0, online_from_scratch=True, online_lr=1e-3),
        # 3. Trust-region delta sweep
        cfg("Latent_Hybrid_lz0.1_d0.02_val_olr2e-4", adapter_delta=0.02),
        cfg("Latent_Hybrid_lz0.1_d0.05_val_olr2e-4", adapter_delta=0.05),
        cfg("Latent_Hybrid_lz0.1_d0.20_val_olr2e-4", adapter_delta=0.20),
        # 4. Parameterization: sigma_Z-scaled additive vs multiplicative
        cfg("Latent_AddScaled_lz0.1_d0.1_val_olr2e-4", adapter_form="add_scaled"),
        # 5. Loss ablations
        cfg("Latent_Hybrid_lz0.5_d0.1_val_olr2e-4", lambda_z=0.5),
        cfg("Latent_PureObs_lz0.0_d0.1_val_olr2e-4", lambda_z=0.0),
        cfg("Latent_PureLatent_d0.1_val_olr2e-4", obs_weight=0.0, lambda_z=1.0),
        # 6. Capacity-matched baselines (at both olr=2e-4 and olr=1e-3)
        cfg("ObsAdaY_add_d0.1_val_olr2e-4", adapter_type="obs_aday", adapter_form="add", lambda_z=0.0),
        cfg("ObsAdaY_add_d0.1_val_olr1e-3", adapter_type="obs_aday", adapter_form="add", lambda_z=0.0, online_lr=1e-3),
        cfg("LatentToObsAdaY_add_d0.1_val_olr2e-4", adapter_type="latent_to_obs_aday", adapter_form="add", lambda_z=0.0),
        cfg("LatentToObsAdaY_add_d0.1_val_olr1e-3", adapter_type="latent_to_obs_aday", adapter_form="add", lambda_z=0.0, online_lr=1e-3),
    ]


def run_single_config_in_process(
    cfg,
    pred_len: int,
    encoder,
    forecaster,
    device,
    train_tensors,
    val_tensors,
    val_tr_tensors,
    val_es_tensors,
    test_tensors,
    z_std_train,
    z_std_val,
    base_test,
):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from latent_adapter import HybridLatentAdapterLoss, count_parameters
    from my_train_adapter import (
        apply_adapter_step,
        build_adapter,
        evaluate_online_streaming,
        evaluate_split,
    )
    from my_utils import set_seed

    set_seed(42)
    args = SimpleNamespace(
        features="M",
        seq_len=720,
        label_len=0,
        pred_len=pred_len,
        d_model=32,
        c_out=7,
        step=1,
        batch_size=256,
        encoder_type="AE",
        **cfg,
    )
    f_dim = 0
    c_out_eff = 7

    adapter = build_adapter(args, c_out_eff).float().to(device)
    z_std = z_std_val if args.adapter_train_split == "val" else z_std_train
    if args.adapter_type == "latent_aday" and args.adapter_form == "add_scaled":
        adapter.set_latent_std(z_std)

    n_adapter_params = count_parameters(adapter, trainable_only=True)
    n_backbone_params = count_parameters(forecaster, trainable_only=False)

    criterion = HybridLatentAdapterLoss(
        obs_weight=args.obs_weight,
        lambda_z=args.lambda_z,
        latent_mse_weight=args.adapter_latent_mse_weight,
        latent_cos_weight=args.adapter_latent_cos_weight,
    )

    test_loader = DataLoader(TensorDataset(*test_tensors), batch_size=256, shuffle=False)

    # Offline training
    t0 = time.time()
    actual_epochs = 0
    best_state = copy.deepcopy(adapter.state_dict())
    best_val_mse = float("inf")

    if args.adapter_epochs > 0:
        if args.adapter_train_split == "val":
            tr_loader = DataLoader(TensorDataset(*val_tr_tensors), batch_size=256, shuffle=True)
            es_loader = DataLoader(TensorDataset(*val_es_tensors), batch_size=256, shuffle=False)
        else:
            tr_loader = DataLoader(TensorDataset(*train_tensors), batch_size=256, shuffle=True)
            es_loader = DataLoader(TensorDataset(*val_tensors), batch_size=256, shuffle=False)

        optimizer = torch.optim.Adam(adapter.parameters(), lr=args.adapter_lr)
        patience_cnt = 0

        for epoch in range(args.adapter_epochs):
            actual_epochs = epoch + 1
            adapter.train()
            for z_pred, y_pred_base, z_y, y_target in tr_loader:
                optimizer.zero_grad(set_to_none=True)
                z_pred = z_pred.to(device)
                y_pred_base = y_pred_base.to(device)
                z_y = z_y.to(device)
                y_target = y_target.to(device)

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

            val_m = evaluate_split(
                encoder, forecaster, es_loader, args, device, adapter=adapter, criterion=criterion, cached=True
            )
            if val_m["obs_mse"] < best_val_mse:
                best_val_mse = val_m["obs_mse"]
                best_state = copy.deepcopy(adapter.state_dict())
                patience_cnt = 0
            else:
                patience_cnt += 1
                if patience_cnt >= args.adapter_patience:
                    break

            new_lr = args.adapter_lr * 0.5 * (1.0 + math.cos((epoch + 1) / args.adapter_epochs * math.pi))
            for pg in optimizer.param_groups:
                pg["lr"] = new_lr

        adapter.load_state_dict(best_state)

    train_secs = time.time() - t0

    # Offline evaluation
    off_m = evaluate_split(
        encoder, forecaster, test_loader, args, device, adapter=adapter, criterion=criterion, cached=True
    )

    # Online streaming TTA (cached tensors = bit-for-bit identical, ~5x faster)
    if args.online_from_scratch:
        adapter_online = build_adapter(args, c_out_eff).float().to(device)
        if args.adapter_type == "latent_aday" and args.adapter_form == "add_scaled":
            adapter_online.set_latent_std(z_std)
    else:
        adapter_online = copy.deepcopy(adapter)

    t_on = time.time()
    on_m = evaluate_online_streaming(
        encoder,
        forecaster,
        None,
        adapter_online,
        criterion,
        args,
        device,
        cached_test_tensors=test_tensors,
    )
    online_secs = time.time() - t_on

    base_mse = base_test["obs_mse"]
    base_mae = base_test["obs_mae"]
    off_dmse = 100.0 * (off_m["obs_mse"] - base_mse) / base_mse
    off_dmae = 100.0 * (off_m["obs_mae"] - base_mae) / base_mae
    on_dmse = 100.0 * (on_m["obs_mse"] - base_mse) / base_mse
    on_dmae = 100.0 * (on_m["obs_mae"] - base_mae) / base_mae

    print(
        f"[pl={pred_len:3d}] {cfg['name']:42s} | "
        f"Off MSE={off_m['obs_mse']:.5f} ({off_dmse:+6.2f}%) MAE={off_m['obs_mae']:.5f} ({off_dmae:+6.2f}%) | "
        f"On MSE={on_m['obs_mse']:.5f} ({on_dmse:+6.2f}%) MAE={on_m['obs_mae']:.5f} ({on_dmae:+6.2f}%) | "
        f"LatMSE={on_m['latent_mse']:.5f} TTC={on_m['ttc_pred']:.5f} | {train_secs:.1f}s+{online_secs:.1f}s",
        flush=True,
    )

    return {
        "pred_len": pred_len,
        "name": cfg["name"],
        "adapter_type": args.adapter_type,
        "adapter_form": args.adapter_form,
        "delta": args.adapter_delta,
        "obs_weight": args.obs_weight,
        "lambda_z": args.lambda_z,
        "train_split": args.adapter_train_split,
        "adapter_lr": args.adapter_lr,
        "online_lr": args.online_lr,
        "online_from_scratch": args.online_from_scratch,
        "adapter_params": n_adapter_params,
        "backbone_params": n_backbone_params,
        "actual_epochs": actual_epochs,
        "train_secs": round(train_secs, 2),
        "online_secs": round(online_secs, 2),
        "base_obs_mse": base_mse,
        "base_obs_mae": base_mae,
        "base_latent_mse": base_test["latent_mse"],
        "base_ttc": base_test["ttc_pred"],
        "off_obs_mse": off_m["obs_mse"],
        "off_obs_mae": off_m["obs_mae"],
        "off_dmse_pct": off_dmse,
        "off_dmae_pct": off_dmae,
        "off_latent_mse": off_m["latent_mse"],
        "off_ttc": off_m["ttc_pred"],
        "on_obs_mse": on_m["obs_mse"],
        "on_obs_mae": on_m["obs_mae"],
        "on_dmse_pct": on_dmse,
        "on_dmae_pct": on_dmae,
        "on_latent_mse": on_m["latent_mse"],
        "on_ttc": on_m["ttc_pred"],
        "online_updates": on_m["online_updates"],
    }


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

    # 1. Run full unit suite (including new cached-vs-uncached online parity test!)
    run_subproc([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=REPO_DIR)

    # 2. Download ETTh1 once
    run_subproc(
        [
            sys.executable, "-c",
            'from download_datasets import download_and_save; download_and_save("ETTh1", "./dataset/ETT-small/ETTh1.csv")',
        ],
        cwd=REPO_DIR,
    )

    ae_path = "./checkpoints/AutoEncoder_MLP_MAE_ETTh1_AE_ETTh1_ftM_sl24_dm32_dff64_lradj0_Exp-sl24-lr0.0005-500-32bs_0/checkpoint.pth"
    assert os.path.exists(ae_path), f"Missing AE checkpoint: {ae_path}"

    from torch.utils.data import DataLoader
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
    configs = build_phase_a_configs()

    for pred_len in HORIZONS:
        print(f"\n================ PHASE A: ETTh1 + DLinear (pred_len={pred_len}) ================", flush=True)

        # Train Stage-2 DLinear once for this horizon
        run_subproc(
            [
                sys.executable, "-u", "my_train.py",
                "--gpu_type", gpu_type_arg,
                "--task_name", "long_term_forecast",
                "--is_training", "1",
                "--model_id", f"Latent_DLinear_ETTh1_pl{pred_len}",
                "--model", "DLinear",
                "--data", "ETTh1",
                "--root_path", "./dataset/ETT-small/",
                "--data_path", "ETTh1.csv",
                "--features", "M",
                "--use_norm", "1",
                "--seq_len", "720",
                "--label_len", "0",
                "--pred_len", str(pred_len),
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
                "--use_latent", "--encoder_type", "AE", "--ae_type", "MLP", "--ae_loss", "MAE",
                "--autoencoder_path", ae_path,
                "--load_pretrained_ae", "1",
                "--freeze_encoder", "--freeze_decoder",
                "--mse_weight", "10.0", "--cosine_weight", "15.0",
                "--perceptual_weight", "0.0", "--reconstruction_weight", "0.0",
                "--num_workers", "2",
                "--des", "PhaseA", "--itr", "1",
                "--result_csv", "stage2_phase_a.csv",
                "--result_txt", "result/stage2_phase_a.txt",
            ],
            cwd=REPO_DIR,
        )

        ckpts = sorted(
            glob.glob(f"./checkpoints/LatentV20_AE_MAE_long_term_forecast_Latent_DLinear_ETTh1_pl{pred_len}_*/checkpoint.pth"),
            key=os.path.getmtime,
        )
        assert ckpts, f"Stage-2 checkpoint missing for pred_len={pred_len}"
        fc_ckpt = ckpts[-1]

        # Load frozen AE & Stage-2 forecaster in-process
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
            pred_len=pred_len,
            step=1,
            batch_size=256,
            num_workers=2,
            augmentation_ratio=0,
            enc_in=7, dec_in=7, c_out=7,
            d_model=32, d_ff=64, moving_avg=25,
            ae_type="MLP", encoder_type="AE",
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

        # Pre-diagnostics on val split
        diag = run_pre_diagnostics(
            encoder=encoder,
            forecaster=forecaster,
            data_loader=val_loader,
            device=device,
            pred_len=pred_len,
            delta=0.1,
            max_batches=16,
        )
        (WORK_ROOT / f"diagnostics_pl{pred_len}.json").write_text(json.dumps(diag, indent=2))
        print(f"Saved diagnostics_pl{pred_len}.json (headroom={diag['gate2_decoder_headroom']['headroom_ratio']:.4f})", flush=True)

        # Cache train / val / test sequentially ONCE
        t_c = time.time()
        val_seq_loader = DataLoader(val_data, batch_size=256, shuffle=False, drop_last=False, num_workers=0)
        cached_tr_loader, z_std_train = build_cached_loader(encoder, forecaster, train_loader, loader_args, device, shuffle=False)
        cached_va_loader, z_std_val = build_cached_loader(encoder, forecaster, val_seq_loader, loader_args, device, shuffle=False)
        cached_te_loader, _ = build_cached_loader(encoder, forecaster, test_loader, loader_args, device, shuffle=False)

        train_tensors = cached_tr_loader.dataset.tensors
        val_tensors = cached_va_loader.dataset.tensors
        test_tensors = cached_te_loader.dataset.tensors

        # Chronological 80/20 split of val for val-split adapter training
        n_val = val_tensors[0].shape[0]
        split_idx = max(1, int(0.8 * n_val))
        val_tr_tensors = tuple(t[:split_idx] for t in val_tensors)
        val_es_tensors = tuple(t[split_idx:] for t in val_tensors)
        print(f"Cached train/val/test tensors for pl={pred_len} in {time.time() - t_c:.2f}s (N_test={test_tensors[0].shape[0]})", flush=True)

        # Evaluate frozen baseline
        base_test = evaluate_split(
            encoder, forecaster, cached_te_loader, loader_args, device, adapter=None, cached=True
        )
        print(
            f"[Base pl={pred_len}] Test Obs MSE={base_test['obs_mse']:.6f} | MAE={base_test['obs_mae']:.6f} "
            f"| LatMSE={base_test['latent_mse']:.6f} | TTC={base_test['ttc_pred']:.5f}",
            flush=True,
        )

        # Sweep all 17 Phase A configs in-process
        for cfg in configs:
            row = run_single_config_in_process(
                cfg=cfg,
                pred_len=pred_len,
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
            all_rows.append(row)

    # Save consolidated CSV & ranked text summary to /kaggle/working
    csv_path = WORK_ROOT / "phase_a_sweep.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    summary_lines = []
    for pl in HORIZONS:
        sub = [r for r in all_rows if r["pred_len"] == pl]
        sub_sorted = sorted(sub, key=lambda r: r["on_obs_mse"])
        summary_lines.append(f"=== ETTh1 + DLinear pred_len={pl} (Base MSE={sub[0]['base_obs_mse']:.6f}, MAE={sub[0]['base_obs_mae']:.6f}, TTC={sub[0]['base_ttc']:.5f}) ===")
        for r in sub_sorted:
            summary_lines.append(
                f"  {r['name']:42s} | Off: {r['off_obs_mse']:.5f} ({r['off_dmse_pct']:+6.2f}%) MAE={r['off_obs_mae']:.5f} | "
                f"On: {r['on_obs_mse']:.5f} ({r['on_dmse_pct']:+6.2f}%) MAE={r['on_obs_mae']:.5f} ({r['on_dmae_pct']:+6.2f}%) | "
                f"LatMSE={r['on_latent_mse']:.5f} TTC={r['on_ttc']:.5f}"
            )
        summary_lines.append("")

    summary_text = "\n".join(summary_lines)
    (WORK_ROOT / "phase_a_summary.txt").write_text(summary_text)
    print("\n" + summary_text, flush=True)

    stage2_csv = REPO_DIR / "stage2_phase_a.csv"
    if stage2_csv.exists():
        shutil.copy2(stage2_csv, WORK_ROOT / "stage2_phase_a.csv")

    (WORK_ROOT / "phase_a_status.txt").write_text("PHASE_A_SWEEP_COMPLETE\n")
    print("=== PHASE A SWEEP COMPLETED SUCCESSFULLY ===", flush=True)


if __name__ == "__main__":
    main()
