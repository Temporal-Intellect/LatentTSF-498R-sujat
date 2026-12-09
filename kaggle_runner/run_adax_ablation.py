"""
Controlled Latent-AdaX and Latent-AdaX+Y Experiment on MLP_SOFTPLUS & MLP_SILU
(ETTh1 + DLinear, pred_len=336, Pure Latent Loss).

Tests whether routing perturbations through the frozen Stage-2 forecaster F
(Latent-AdaX: Z_X -> Z_X_tilde -> F -> Z_Y_tilde -> D -> Y_tilde) acts as a
natural temporal smoother that:
  1. Stabilizes Softplus (preventing Latent-AdaY's online DC-offset overshoot
     while keeping Softplus's strong 0.4145 Stage-2 base and 89.7% alignment),
  2. Captures cross-channel lookback interactions missing in channel-independent
     DLinear, and
  3. Combines with Latent-AdaY (composite Ada-X+Y) on SiLU & Softplus.

Outputs written to /kaggle/working/:
  - adax_ablation.csv
  - adax_summary.txt
  - adax_status.txt
"""

import copy
import csv
import glob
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
AE_TYPES = globals().get("AE_TYPES", ["MLP_SOFTPLUS", "MLP_SILU"])
LATENT_OBS_WEIGHT = float(globals().get("LATENT_OBS_WEIGHT", 0.0))
LATENT_LAMBDA_Z = float(globals().get("LATENT_LAMBDA_Z", 1.0))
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


def build_adax_configs():
    base = dict(
        mode="latent_adax",      # latent_adax | latent_adaxy | obs_aday
        form="add_scaled",       # mul | add_scaled | add
        delta=0.10,
        rank=32,
        temporal_hidden_x=32,
        temporal_hidden_y=64,
        obs_weight=LATENT_OBS_WEIGHT,
        lambda_z=LATENT_LAMBDA_Z,
        adapter_lr=3e-4,
        adapter_epochs=15,
        adapter_patience=4,
        adapter_grad_clip=1.0,
        online_lr=2e-4,
        online_grad_clip=1.0,
        online_from_scratch=False,
    )

    def cfg(name, **overrides):
        d = dict(base)
        d.update(overrides)
        d["name"] = name
        return d

    return [
        # Latent-AdaX multiplicative delta sweep
        cfg("LatentAdaX_mul_d0.05", form="mul", delta=0.05),
        cfg("LatentAdaX_mul_d0.10", form="mul", delta=0.10),
        cfg("LatentAdaX_mul_d0.20", form="mul", delta=0.20),
        # Latent-AdaX sigma_Z-scaled additive delta sweep
        cfg("LatentAdaX_addScaled_d0.05", form="add_scaled", delta=0.05),
        cfg("LatentAdaX_addScaled_d0.10", form="add_scaled", delta=0.10),
        cfg("LatentAdaX_addScaled_d0.20", form="add_scaled", delta=0.20),
        # Gentler online LR check (important for Softplus's larger latent scale)
        cfg("LatentAdaX_addScaled_d0.05_olr5e-5", form="add_scaled", delta=0.05, online_lr=5e-5),
        # Pure online-from-scratch (no offline val pretraining)
        cfg("LatentAdaX_scratch_addScaled_d0.10", form="add_scaled", delta=0.10, adapter_epochs=0, online_from_scratch=True),
        # Composite Latent-AdaX+Y
        cfg("LatentAdaXY_addScaled_d0.05", mode="latent_adaxy", form="add_scaled", delta=0.05),
        cfg("LatentAdaXY_mul_d0.10", mode="latent_adaxy", form="mul", delta=0.10),
        # Reference Obs-AdaY baseline (pure obs MSE)
        cfg("ObsAdaY_add_d0.10", mode="obs_aday", form="add", delta=0.10, obs_weight=1.0, lambda_z=0.0),
    ]


def cache_encoded_split(encoder, forecaster, data_loader, pred_len, device):
    """
    Precomputes frozen (z_x, z_pred_base, y_pred_base, z_y, y_target) once on CPU.
    """
    import torch

    zx_l, zp_l, yp_l, zy_l, yt_l = [], [], [], [], []
    encoder.eval()
    forecaster.eval()
    with torch.no_grad():
        for bx, by, bxm, bym in data_loader:
            bx = bx.float().to(device)
            by = by.float().to(device)
            yt = by[:, -pred_len:, :]
            zx = encoder.encode(bx)
            zy = encoder.encode(yt)
            zp = forecaster(zx, None, None, None)[:, -pred_len:, :]
            yp = encoder.decode(zp)
            zx_l.append(zx.cpu())
            zp_l.append(zp.cpu())
            yp_l.append(yp.cpu())
            zy_l.append(zy.cpu())
            yt_l.append(yt.cpu())

    zx_all = torch.cat(zx_l, dim=0)
    zp_all = torch.cat(zp_l, dim=0)
    yp_all = torch.cat(yp_l, dim=0)
    zy_all = torch.cat(zy_l, dim=0)
    yt_all = torch.cat(yt_l, dim=0)
    z_std = zy_all.reshape(-1, zy_all.shape[-1]).std(dim=0)
    return (zx_all, zp_all, yp_all, zy_all, yt_all), z_std


def forward_mode(mode, adapter, encoder, forecaster, z_x, z_pred_base, y_pred_base, pred_len):
    if mode == "latent_adax":
        z_x_tilde = adapter(z_x)
        z_tilde = forecaster(z_x_tilde, None, None, None)[:, -pred_len:, :]
        y_tilde = encoder.decode(z_tilde)
        return y_tilde, z_tilde
    elif mode == "latent_adaxy":
        z_x_tilde = adapter.adapt_x(z_x)
        z_pred = forecaster(z_x_tilde, None, None, None)[:, -pred_len:, :]
        z_tilde = adapter.adapt_y(z_pred)
        y_tilde = encoder.decode(z_tilde)
        return y_tilde, z_tilde
    elif mode == "obs_aday":
        y_tilde = adapter(y_pred_base)
        return y_tilde, None
    raise ValueError(f"Unknown mode: {mode}")


def eval_tensors(mode, adapter, encoder, forecaster, tensors, pred_len, device):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from latent_adapter import compute_latent_geometry
    from utils.metrics import metric

    if adapter is not None:
        adapter.eval()
    loader = DataLoader(TensorDataset(*tensors), batch_size=256, shuffle=False)
    preds_y, trues_y, preds_z, trues_z = [], [], [], []
    with torch.no_grad():
        for zx, zp, yp, zy, yt in loader:
            zx, zp, yp, zy, yt = zx.to(device), zp.to(device), yp.to(device), zy.to(device), yt.to(device)
            if adapter is None:
                y_out, z_out = yp, zp
            else:
                y_out, z_t = forward_mode(mode, adapter, encoder, forecaster, zx, zp, yp, pred_len)
                z_out = z_t if z_t is not None else encoder.encode(y_out)
            preds_y.append(y_out.cpu().numpy())
            trues_y.append(yt.cpu().numpy())
            preds_z.append(z_out.cpu())
            trues_z.append(zy.cpu())

    py = np.concatenate(preds_y, axis=0)
    ty = np.concatenate(trues_y, axis=0)
    mae, mse, _, _, _ = metric(py, ty)
    geom = compute_latent_geometry(torch.cat(preds_z, dim=0), torch.cat(trues_z, dim=0))
    return {
        "obs_mse": float(mse),
        "obs_mae": float(mae),
        "latent_mse": geom["latent_mse"],
        "ttc_pred": geom["ttc_pred"],
    }


def eval_online_adax(mode, adapter, encoder, forecaster, test_tensors, criterion, pred_len, online_lr, online_grad_clip, device):
    import numpy as np
    import torch
    from latent_adapter import DelayedOnlineQueue, compute_latent_geometry
    from utils.metrics import metric

    zx_all, zp_all, yp_all, zy_all, yt_all = test_tensors
    n_test = zx_all.shape[0]
    queue = DelayedOnlineQueue(pred_len=pred_len)
    opt = torch.optim.Adam(adapter.parameters(), lr=online_lr)

    preds_y, trues_y, preds_z, trues_z = [], [], [], []
    n_updates = 0

    for idx in range(n_test):
        origin = idx + 720
        zx = zx_all[idx : idx + 1].to(device)
        zp = zp_all[idx : idx + 1].to(device)
        yp = yp_all[idx : idx + 1].to(device)
        zy = zy_all[idx : idx + 1].to(device)
        yt = yt_all[idx : idx + 1].to(device)

        # 1. Predict strictly BEFORE any update
        adapter.eval()
        with torch.no_grad():
            y_out, z_t = forward_mode(mode, adapter, encoder, forecaster, zx, zp, yp, pred_len)
            z_out = z_t if z_t is not None else encoder.encode(y_out)
        preds_y.append(y_out.cpu().numpy())
        trues_y.append(yt.cpu().numpy())
        preds_z.append(z_out.cpu())
        trues_z.append(zy.cpu())

        # 2. Enqueue sealed window
        queue.push(origin, zp, yp, yt, zy, z_x=zx)

        # 3. Adapt ONLY on strictly matured past windows
        ready = queue.pop_ready(origin)
        if ready:
            adapter.train()
            for rec in ready:
                opt.zero_grad(set_to_none=True)
                rzx = rec.z_x.to(device)
                rzp = rec.z_pred.to(device)
                ryp = rec.y_pred.to(device)
                rzy = rec.z_y.to(device)
                ryt = rec.y_true.to(device)

                y_upd, z_upd = forward_mode(mode, adapter, encoder, forecaster, rzx, rzp, ryp, pred_len)
                loss_dict = criterion(
                    y_upd,
                    ryt,
                    z_upd if mode in ("latent_adax", "latent_adaxy") else None,
                    rzy if mode in ("latent_adax", "latent_adaxy") else None,
                )
                loss_dict["total"].backward()
                if online_grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(adapter.parameters(), online_grad_clip)
                opt.step()
                n_updates += 1

    py = np.concatenate(preds_y, axis=0)
    ty = np.concatenate(trues_y, axis=0)
    mae, mse, _, _, _ = metric(py, ty)
    geom = compute_latent_geometry(torch.cat(preds_z, dim=0), torch.cat(trues_z, dim=0))
    return {
        "obs_mse": float(mse),
        "obs_mae": float(mae),
        "latent_mse": geom["latent_mse"],
        "ttc_pred": geom["ttc_pred"],
        "online_updates": n_updates,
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
    from torch.utils.data import DataLoader, TensorDataset

    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}", flush=True)
    gpu_type_arg = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

    run_subproc(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "einops", "reformer-pytorch", "local-attention", "PyWavelets",
            "sktime", "datasets", "huggingface_hub", "patool", "wandb",
        ]
    )

    # 1. Run full unit suite (now 11 tests including AdaX / AdaXY gradient flow through frozen DLinear!)
    run_subproc([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=REPO_DIR)

    # 2. Download ETTh1 once
    run_subproc(
        [
            sys.executable, "-c",
            'from download_datasets import download_and_save; download_and_save("ETTh1", "./dataset/ETT-small/ETTh1.csv")',
        ],
        cwd=REPO_DIR,
    )

    from kaggle_runner.run_smooth_ae_ablation import train_stage1_ae
    from latent_adapter import (
        FactorizedLatentAdaX,
        FactorizedLatentAdaXY,
        FactorizedObsAdaY,
        HybridLatentAdapterLoss,
        count_parameters,
    )
    from my_AE import get_autoencoder
    from my_train_adapter import freeze_module, load_state_dict_flexible
    from my_utils import get_data, model_dict, set_seed

    all_rows = []
    arm_headers = []
    configs = build_adax_configs()

    for ae_type in AE_TYPES:
        print(f"\n================ ADA-X ARM: {ae_type} (ETTh1 + DLinear, pl={PRED_LEN}) ================", flush=True)

        ae_path, ae_test_mse, ae_test_mae = train_stage1_ae(ae_type, device)

        run_subproc(
            [
                sys.executable, "-u", "my_train.py",
                "--gpu_type", gpu_type_arg,
                "--task_name", "long_term_forecast",
                "--is_training", "1",
                "--model_id", f"AdaX_{ae_type}_DLinear_ETTh1_pl{PRED_LEN}",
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
                "--des", f"AdaX{ae_type}", "--itr", "1",
                "--result_csv", "stage2_adax.csv",
                "--result_txt", "result/stage2_adax.txt",
            ],
            cwd=REPO_DIR,
        )

        ckpts = sorted(
            glob.glob(f"./checkpoints/LatentV20_AE_MAE_long_term_forecast_AdaX_{ae_type}_DLinear_ETTh1_pl{PRED_LEN}_*/checkpoint.pth"),
            key=os.path.getmtime,
        )
        assert ckpts, f"Stage-2 checkpoint missing for {ae_type}"
        fc_ckpt = ckpts[-1]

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
        val_data, _ = get_data(loader_args, flag="val")
        test_data, test_loader = get_data(loader_args, flag="test")
        val_seq_loader = DataLoader(val_data, batch_size=256, shuffle=False, drop_last=False, num_workers=0)

        encoder = get_autoencoder(loader_args).float().to(device)
        load_state_dict_flexible(encoder, ae_path, device)
        freeze_module(encoder)

        fc_args = copy.copy(loader_args)
        fc_args.enc_in = fc_args.dec_in = fc_args.c_out = 32
        forecaster = model_dict["DLinear"].Model(fc_args).float().to(device)
        load_state_dict_flexible(forecaster, fc_ckpt, device)
        freeze_module(forecaster)

        # Cache encoded val & test tensors once
        t_c = time.time()
        val_tensors, z_std_val = cache_encoded_split(encoder, forecaster, val_seq_loader, PRED_LEN, device)
        test_tensors, _ = cache_encoded_split(encoder, forecaster, test_loader, PRED_LEN, device)
        n_val = val_tensors[0].shape[0]
        split_idx = max(1, int(0.8 * n_val))
        val_tr_tensors = tuple(t[:split_idx] for t in val_tensors)
        val_es_tensors = tuple(t[split_idx:] for t in val_tensors)
        print(f"Cached encoded val/test tensors in {time.time() - t_c:.2f}s", flush=True)

        base_test = eval_tensors("latent_adax", None, encoder, forecaster, test_tensors, PRED_LEN, device)
        print(
            f"[Base {ae_type:12s}] Test Obs MSE={base_test['obs_mse']:.6f} | MAE={base_test['obs_mae']:.6f} "
            f"| LatMSE={base_test['latent_mse']:.6f} | TTC={base_test['ttc_pred']:.5f}",
            flush=True,
        )
        arm_headers.append((ae_type, ae_test_mse, base_test))

        for cfg in configs:
            set_seed(42)
            mode = cfg["mode"]
            if mode == "latent_adax":
                adapter = FactorizedLatentAdaX(
                    seq_len=720, d_model=32, delta=cfg["delta"], rank=cfg["rank"],
                    temporal_hidden=cfg["temporal_hidden_x"], form=cfg["form"]
                ).float().to(device)
                if cfg["form"] == "add_scaled":
                    adapter.set_latent_std(z_std_val)
            elif mode == "latent_adaxy":
                adapter = FactorizedLatentAdaXY(
                    seq_len=720, pred_len=PRED_LEN, d_model=32, delta_x=cfg["delta"], delta_y=cfg["delta"],
                    rank=cfg["rank"], temporal_hidden_x=cfg["temporal_hidden_x"],
                    temporal_hidden_y=cfg["temporal_hidden_y"], form=cfg["form"]
                ).float().to(device)
                if cfg["form"] == "add_scaled":
                    adapter.set_latent_std(z_std_val)
            else:
                adapter = FactorizedObsAdaY(
                    pred_len=PRED_LEN, c_out=7, delta=cfg["delta"], rank=cfg["rank"],
                    temporal_hidden=cfg["temporal_hidden_y"], form="add"
                ).float().to(device)

            n_params = count_parameters(adapter, trainable_only=True)
            criterion = HybridLatentAdapterLoss(obs_weight=cfg["obs_weight"], lambda_z=cfg["lambda_z"])

            # Offline training on val 80/20
            t0 = time.time()
            actual_epochs = 0
            best_state = copy.deepcopy(adapter.state_dict())
            best_val_mse = float("inf")
            if cfg["adapter_epochs"] > 0:
                tr_loader = DataLoader(TensorDataset(*val_tr_tensors), batch_size=256, shuffle=True)
                opt = torch.optim.Adam(adapter.parameters(), lr=cfg["adapter_lr"])
                patience_cnt = 0
                for ep in range(cfg["adapter_epochs"]):
                    actual_epochs = ep + 1
                    adapter.train()
                    for zx, zp, yp, zy, yt in tr_loader:
                        opt.zero_grad(set_to_none=True)
                        zx, zp, yp, zy, yt = zx.to(device), zp.to(device), yp.to(device), zy.to(device), yt.to(device)
                        y_t, z_t = forward_mode(mode, adapter, encoder, forecaster, zx, zp, yp, PRED_LEN)
                        loss_dict = criterion(
                            y_t, yt,
                            z_t if mode in ("latent_adax", "latent_adaxy") else None,
                            zy if mode in ("latent_adax", "latent_adaxy") else None,
                        )
                        loss_dict["total"].backward()
                        if cfg["adapter_grad_clip"] > 0:
                            torch.nn.utils.clip_grad_norm_(adapter.parameters(), cfg["adapter_grad_clip"])
                        opt.step()

                    val_m = eval_tensors(mode, adapter, encoder, forecaster, val_es_tensors, PRED_LEN, device)
                    if val_m["obs_mse"] < best_val_mse:
                        best_val_mse = val_m["obs_mse"]
                        best_state = copy.deepcopy(adapter.state_dict())
                        patience_cnt = 0
                    else:
                        patience_cnt += 1
                        if patience_cnt >= cfg["adapter_patience"]:
                            break
                    new_lr = cfg["adapter_lr"] * 0.5 * (1.0 + math.cos((ep + 1) / cfg["adapter_epochs"] * math.pi))
                    for pg in opt.param_groups:
                        pg["lr"] = new_lr
                adapter.load_state_dict(best_state)
            train_secs = time.time() - t0

            off_m = eval_tensors(mode, adapter, encoder, forecaster, test_tensors, PRED_LEN, device)

            # Online streaming TTA
            adapter_on = copy.deepcopy(adapter)
            t_on = time.time()
            on_m = eval_online_adax(
                mode, adapter_on, encoder, forecaster, test_tensors, criterion,
                PRED_LEN, cfg["online_lr"], cfg["online_grad_clip"], device
            )
            on_secs = time.time() - t_on

            bmse, bmae = base_test["obs_mse"], base_test["obs_mae"]
            off_dmse = 100.0 * (off_m["obs_mse"] - bmse) / bmse
            off_dmae = 100.0 * (off_m["obs_mae"] - bmae) / bmae
            on_dmse = 100.0 * (on_m["obs_mse"] - bmse) / bmse
            on_dmae = 100.0 * (on_m["obs_mae"] - bmae) / bmae

            print(
                f"[{ae_type:12s}] {cfg['name']:34s} (p={n_params:6d}) | "
                f"Off: {off_m['obs_mse']:.5f} ({off_dmse:+6.2f}%) MAE={off_m['obs_mae']:.5f} | "
                f"On: {on_m['obs_mse']:.5f} ({on_dmse:+6.2f}%) MAE={on_m['obs_mae']:.5f} ({on_dmae:+6.2f}%) | "
                f"LatMSE={on_m['latent_mse']:.5f} TTC={on_m['ttc_pred']:.5f} | {train_secs:.1f}s+{on_secs:.1f}s",
                flush=True,
            )

            all_rows.append(
                dict(
                    ae_type=ae_type,
                    name=cfg["name"],
                    mode=mode,
                    form=cfg["form"],
                    delta=cfg["delta"],
                    obs_weight=cfg["obs_weight"],
                    lambda_z=cfg["lambda_z"],
                    online_lr=cfg["online_lr"],
                    adapter_params=n_params,
                    actual_epochs=actual_epochs,
                    base_obs_mse=bmse,
                    base_obs_mae=bmae,
                    base_latent_mse=base_test["latent_mse"],
                    base_ttc=base_test["ttc_pred"],
                    off_obs_mse=off_m["obs_mse"],
                    off_obs_mae=off_m["obs_mae"],
                    off_dmse_pct=off_dmse,
                    off_dmae_pct=off_dmae,
                    on_obs_mse=on_m["obs_mse"],
                    on_obs_mae=on_m["obs_mae"],
                    on_dmse_pct=on_dmse,
                    on_dmae_pct=on_dmae,
                    on_latent_mse=on_m["latent_mse"],
                    on_ttc=on_m["ttc_pred"],
                    online_updates=on_m["online_updates"],
                )
            )

    csv_path = WORK_ROOT / "adax_ablation.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    lines = [
        f"=== LATENT ADA-X & ADA-X+Y ABLATION (ETTh1 + DLinear, pl={PRED_LEN} | obs_w={LATENT_OBS_WEIGHT}, lambda_z={LATENT_LAMBDA_Z}) ===",
        "",
    ]
    for ae_type, ae_mse, base_t in arm_headers:
        lines.append(
            f"--- {ae_type:12s} | AE Recon MSE={ae_mse:.5f} | Base MSE={base_t['obs_mse']:.5f} "
            f"MAE={base_t['obs_mae']:.5f} | LatMSE={base_t['latent_mse']:.5f} TTC={base_t['ttc_pred']:.5f} ---"
        )
        for r in [x for x in all_rows if x["ae_type"] == ae_type]:
            lines.append(
                f"  {r['name']:34s} | Off: {r['off_obs_mse']:.5f} ({r['off_dmse_pct']:+6.2f}%) | "
                f"On: {r['on_obs_mse']:.5f} ({r['on_dmse_pct']:+6.2f}%) MAE={r['on_obs_mae']:.5f} ({r['on_dmae_pct']:+6.2f}%) | "
                f"LatMSE={r['on_latent_mse']:.5f} TTC={r['on_ttc']:.5f}"
            )
        lines.append("")

    summary_txt = "\n".join(lines)
    (WORK_ROOT / "adax_summary.txt").write_text(summary_txt)
    print("\n" + summary_txt, flush=True)
    (WORK_ROOT / "adax_status.txt").write_text("ADAX_ABLATION_COMPLETE\n")
    print("=== ADA-X ABLATION COMPLETED SUCCESSFULLY ===", flush=True)


if __name__ == "__main__":
    main()
