"""
Kaggle GPU runner for LatentTSF Residual Diagnostics (Tests 1 and 4).

Trains frozen Stage-2 LatentTSF baselines (paper recipe: alpha=10, beta=15,
perceptual=0, frozen pretrained MLP AE) across a diverse matrix of datasets,
backbones, horizons, and dimensionality regimes (expansion D > C and
compression D < C), then runs diagnose_residuals.py on each checkpoint.

All JSON reports and a consolidated markdown summary table are copied to
/kaggle/working/ for retrieval via `kaggle kernels output`.
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

DATASET_INPUT_SLUG = globals().get("DATASET_INPUT_SLUG", "latenttsf-residual-diag-code")
STAGE2_EPOCHS = globals().get("STAGE2_EPOCHS", 50)

WORK_ROOT = Path("/kaggle/working")
REPO_DIR = Path("/tmp/LatentTSF_Diag")


DATASET_CONFIGS = {
    "ETTh1": {
        "hf_name": "ETTh1",
        "data_name": "ETTh1",
        "root_path": "./dataset/ETT-small/",
        "data_path": "ETTh1.csv",
        "enc_in": 7,
        "d_model": 32,
        "d_ff": 64,
        "ae_path": "./checkpoints/AutoEncoder_MLP_MAE_ETTh1_AE_ETTh1_ftM_sl24_dm32_dff64_lradj0_Exp-sl24-lr0.0005-500-32bs_0/checkpoint.pth",
        "batch_size": 256,
        "lr": 0.0003,
        "accum_steps": 1,
        "step": 1,
        "n_jac": 2000,
    },
    "weather": {
        "hf_name": "weather",
        "data_name": "custom",
        "root_path": "./dataset/weather/",
        "data_path": "weather.csv",
        "enc_in": 21,
        "d_model": 64,
        "d_ff": 128,
        "ae_path": "./checkpoints/AutoEncoder_MLP_MAE_weather_AE_custom_ftM_sl24_dm64_dff128_lradj0_Exp-sl24-lr0.0005-500-32bs_0/checkpoint.pth",
        "batch_size": 256,
        "lr": 0.001,
        "accum_steps": 1,
        "step": 1,
        "n_jac": 2000,
    },
    "electricity": {
        "hf_name": "electricity",
        "data_name": "custom",
        "root_path": "./dataset/electricity/",
        "data_path": "electricity.csv",
        "enc_in": 321,
        "d_model": 512,
        "d_ff": 1024,
        "ae_path": "./checkpoints/AutoEncoder_MLP_MAE_electricity_AE_custom_ftM_sl24_dm512_dff1024_lradj0_Exp-lr0.0001-500-16bs_0/checkpoint.pth",
        "batch_size": 32,
        "lr": 0.001,
        "accum_steps": 1,
        "step": 60,
        "n_jac": 600,
    },
    "traffic": {
        "hf_name": "traffic",
        "data_name": "custom",
        "root_path": "./dataset/traffic/",
        "data_path": "traffic.csv",
        "enc_in": 862,
        "d_model": 512,
        "d_ff": 1024,
        "ae_path": "./checkpoints/AutoEncoder_MLP_MAE_traffic_AE_custom_ftM_sl24_dm512_dff1024_lradj0_Exp-lr0.0001-500-16bs_0/checkpoint.pth",
        "batch_size": 32,
        "lr": 0.0005,
        "accum_steps": 4,
        "step": 60,
        "n_jac": 400,
    },
}

# Matrix: (dataset, model, pred_len)
EXPERIMENTS = [
    ("ETTh1", "DLinear", 96),
    ("ETTh1", "DLinear", 336),
    ("ETTh1", "iTransformer", 96),
    ("weather", "DLinear", 96),
    ("weather", "iTransformer", 96),
    ("electricity", "DLinear", 96),
    ("traffic", "DLinear", 96),
]


def run(cmd, cwd=None):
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
        if (c / "diagnose_residuals.py").exists():
            return c
    for p in Path("/kaggle/input").rglob("diagnose_residuals.py"):
        return p.parent
    raise FileNotFoundError("Could not locate mounted LatentTSF repo with diagnose_residuals.py under /kaggle/input")


def format_markdown_summary(reports: list[dict]) -> str:
    lines = [
        "# LatentTSF Residual Diagnostics Summary (Tests 1 & 4)",
        "",
        "## Test 1 — Autocorrelation (Strict h=1 Errors, Lag 24 Ljung-Box)",
        "",
        "| Dataset | Model | H | C→D | R_Z dead | R_Z %p<1e-6 | R_Z |ACF1| | R_Y %p<1e-6 | R_Y |ACF1| | WN ctrl %p<0.05 (Z/Y) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in reports:
        if "error" in r:
            lines.append(f"| {r['dataset']} | {r['model']} | {r['pred_len']} | ERROR | {r['error']} | - | - | - | - | - |")
            continue
        cfg = r["config"]
        rz = r["test1_autocorrelation"]["latent_RZ"]["h1_errors"]
        ry = r["test1_autocorrelation"]["obs_RY"]["h1_errors"]
        wn_z = r["test1_autocorrelation"]["latent_RZ"]["white_noise_control_h1"]["ljung_box"]["lag_24"]["frac_p_lt_0.05"]
        wn_y = r["test1_autocorrelation"]["obs_RY"]["white_noise_control_h1"]["ljung_box"]["lag_24"]["frac_p_lt_0.05"]
        lines.append(
            f"| {cfg['dataset']} | {cfg['model']} | {cfg['pred_len']} | {cfg['enc_in']}→{cfg['d_model']} | "
            f"{rz['n_dead_channels']}/{rz['n_channels']} | "
            f"{rz['ljung_box']['lag_24']['frac_p_lt_1e-6']*100:.1f}% | {rz['acf_lag_1']['mean_abs']:.3f} | "
            f"{ry['ljung_box']['lag_24']['frac_p_lt_1e-6']*100:.1f}% | {ry['acf_lag_1']['mean_abs']:.3f} | "
            f"{wn_z*100:.1f}% / {wn_y*100:.1f}% |"
        )

    lines += [
        "",
        "## Test 4 — Latent-to-Observation Bridge (AE Floor, Decoder Jacobian, Subspace Projection)",
        "",
        "| Dataset | Model | H | Fcst MSE | AE Floor | Headroom | κ(J_D) med | row(R_Z) | row(R_Z_hat) | Iso base | Ridge Z R² | Obs MSE (0→0.25→1.0) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in reports:
        if "error" in r:
            continue
        cfg = r["config"]
        af = r["test4_latent_obs_bridge"]["ae_floor_and_headroom"]
        jg = r["test4_latent_obs_bridge"]["jacobian_geometry"]
        sp = r["test4_latent_obs_bridge"]["subspace_projection"]
        step_mse = sp["adjoint_check"]["decoded_obs_mse_along_ridge_rZhat"]
        lines.append(
            f"| {cfg['dataset']} | {cfg['model']} | {cfg['pred_len']} | "
            f"{af['forecast_mse']:.4f} | {af['ae_recon_mse']:.4f} | {af['headroom_ratio']*100:.1f}% | "
            f"{jg['cond_median']:.2f} | {sp['total_RZ_row_energy_frac']*100:.1f}% | "
            f"{sp['pred_RZ_hat_row_energy_frac']*100:.1f}% | {sp['isotropic_row_baseline']*100:.1f}% | "
            f"{sp['ridge_probe_test_latent_r2']:.4f} | "
            f"{step_mse['eta_0.0']:.4f}→{step_mse['eta_0.25']:.4f}→{step_mse['eta_1.0']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def main():
    t0 = time.time()
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    src_repo = locate_input_repo()
    print(f"Found mounted repo at: {src_repo}", flush=True)
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    shutil.copytree(src_repo, REPO_DIR)
    os.chdir(REPO_DIR)

    import torch
    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    run(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "einops", "reformer-pytorch", "local-attention",
            "PyWavelets", "sktime", "datasets", "huggingface_hub", "patool", "wandb",
        ]
    )

    gpu_type_arg = "cuda" if torch.cuda.is_available() else "cpu"

    # Download needed datasets once
    needed_datasets = sorted(set(ds for ds, _, _ in EXPERIMENTS))
    for ds_key in needed_datasets:
        cfg = DATASET_CONFIGS[ds_key]
        save_path = os.path.join(cfg["root_path"], cfg["data_path"])
        run(
            [
                sys.executable, "-c",
                f'from download_datasets import download_and_save; download_and_save({cfg["hf_name"]!r}, {save_path!r})',
            ],
            cwd=REPO_DIR,
        )

    out_dir = WORK_ROOT / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_reports = []

    for ds_key, model_name, pred_len in EXPERIMENTS:
        cfg = DATASET_CONFIGS[ds_key]
        tag = f"{ds_key}_{model_name}_pl{pred_len}"
        print(f"\n==================== {tag} ====================", flush=True)
        try:
            assert os.path.exists(cfg["ae_path"]), f"Missing AE checkpoint: {cfg['ae_path']}"

            # Stage 2: train frozen-AE LatentTSF forecaster (paper recipe)
            run(
                [
                    sys.executable, "-u", "my_train.py",
                    "--gpu_type", gpu_type_arg,
                    "--task_name", "long_term_forecast",
                    "--is_training", "1",
                    "--model_id", f"Diag_{model_name}_{ds_key}_pl{pred_len}",
                    "--model", model_name,
                    "--data", cfg["data_name"],
                    "--root_path", cfg["root_path"],
                    "--data_path", cfg["data_path"],
                    "--features", "M",
                    "--use_norm", "1",
                    "--seq_len", "720",
                    "--label_len", "0",
                    "--pred_len", str(pred_len),
                    "--step", str(cfg["step"]),
                    "--enc_in", str(cfg["enc_in"]),
                    "--dec_in", str(cfg["enc_in"]),
                    "--c_out", str(cfg["enc_in"]),
                    "--d_model", str(cfg["d_model"]),
                    "--d_ff", str(cfg["d_ff"]),
                    "--e_layers", "2",
                    "--d_layers", "1",
                    "--n_heads", "4",
                    "--dropout", "0.1",
                    "--train_epochs", str(STAGE2_EPOCHS),
                    "--batch_size", str(cfg["batch_size"]),
                    "--accum_steps", str(cfg["accum_steps"]),
                    "--learning_rate", str(cfg["lr"]),
                    "--patience", "5",
                    "--seed", "42",
                    "--use_lradj", "1",
                    "--lradj", "cosine",
                    "--use_latent",
                    "--encoder_type", "AE",
                    "--ae_type", "MLP",
                    "--ae_loss", "MAE",
                    "--autoencoder_path", cfg["ae_path"],
                    "--load_pretrained_ae", "1",
                    "--freeze_encoder",
                    "--freeze_decoder",
                    "--mse_weight", "10.0",
                    "--cosine_weight", "15.0",
                    "--perceptual_weight", "0.0",
                    "--reconstruction_weight", "0.0",
                    "--num_workers", "2",
                    "--des", "DiagT1T4",
                    "--itr", "1",
                    "--result_csv", "stage2_diag_results.csv",
                    "--result_txt", "result/stage2_diag_results.txt",
                ],
                cwd=REPO_DIR,
            )

            pattern = f"./checkpoints/LatentV20_AE_MAE_long_term_forecast_Diag_{model_name}_{ds_key}_pl{pred_len}_*/checkpoint.pth"
            ckpts = sorted(glob.glob(pattern), key=os.path.getmtime)
            assert ckpts, f"No Stage-2 checkpoint found matching {pattern}"
            forecaster_ckpt = ckpts[-1]

            report_json = out_dir / f"diag_{tag}.json"
            run(
                [
                    sys.executable, "-u", "diagnose_residuals.py",
                    "--gpu_type", gpu_type_arg,
                    "--model", model_name,
                    "--data", cfg["data_name"],
                    "--root_path", cfg["root_path"],
                    "--data_path", cfg["data_path"],
                    "--features", "M",
                    "--seq_len", "720",
                    "--label_len", "0",
                    "--pred_len", str(pred_len),
                    "--step", str(cfg["step"]),
                    "--enc_in", str(cfg["enc_in"]),
                    "--dec_in", str(cfg["enc_in"]),
                    "--c_out", str(cfg["enc_in"]),
                    "--d_model", str(cfg["d_model"]),
                    "--d_ff", str(cfg["d_ff"]),
                    "--e_layers", "2",
                    "--d_layers", "1",
                    "--n_heads", "4",
                    "--dropout", "0.1",
                    "--ae_type", "MLP",
                    "--autoencoder_path", cfg["ae_path"],
                    "--forecaster_path", forecaster_ckpt,
                    "--batch_size", str(max(64, cfg["batch_size"])),
                    "--num_workers", "2",
                    "--seed", "42",
                    "--n_jacobian_samples", str(cfg["n_jac"]),
                    "--output_json", str(report_json),
                ],
                cwd=REPO_DIR,
            )
            all_reports.append(json.loads(report_json.read_text()))

            # Free disk space after diagnosing this checkpoint
            os.remove(forecaster_ckpt)
        except Exception as exc:
            print(f"[ERROR] {tag} failed: {exc}", flush=True)
            traceback.print_exc()
            all_reports.append({"dataset": ds_key, "model": model_name, "pred_len": pred_len, "error": str(exc)})

    (WORK_ROOT / "diagnostics_all.json").write_text(json.dumps(all_reports, indent=2))
    md = format_markdown_summary(all_reports)
    (WORK_ROOT / "diagnostics_summary.md").write_text(md)
    if (REPO_DIR / "stage2_diag_results.csv").exists():
        shutil.copy2(REPO_DIR / "stage2_diag_results.csv", WORK_ROOT / "stage2_diag_results.csv")

    print("\n" + md, flush=True)
    print(f"\n=== DIAGNOSTICS FINISHED IN {(time.time() - t0)/60:.2f} min ===", flush=True)
    (WORK_ROOT / "diag_status.txt").write_text("DIAGNOSTICS_COMPLETE\n")


if __name__ == "__main__":
    main()
