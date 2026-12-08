"""
Kaggle GPU verification script for Principled Latent-AdaY (Factorized,
Multiplicative, with L_Hybrid).

Executed inside Kaggle's GPU container via kaggle_verify.py.
Outputs written to /kaggle/working/ are retrieved by `kaggle kernels output`.
"""

import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Defaults when executed standalone (overridden by header injected by kaggle_verify.py)
RUN_PILOT = globals().get("RUN_PILOT", True)
STAGE2_EPOCHS = globals().get("STAGE2_EPOCHS", 30)
DATASET_INPUT_SLUG = globals().get("DATASET_INPUT_SLUG", "latenttsf-aday-code")

WORK_ROOT = Path("/kaggle/working")
REPO_DIR = Path("/tmp/LatentTSF")


def run(cmd, cwd=None, env=None):
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=cwd, env=env, check=False)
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
    # Fallback recursive search under /kaggle/input
    for p in Path("/kaggle/input").rglob("latent_adapter.py"):
        return p.parent
    raise FileNotFoundError("Could not locate mounted LatentTSF repo under /kaggle/input")


def main():
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    src_repo = locate_input_repo()
    print(f"Found mounted repo at: {src_repo}", flush=True)
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    shutil.copytree(src_repo, REPO_DIR)
    os.chdir(REPO_DIR)

    # Report GPU status
    import torch
    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    # Install lightweight missing TSLib deps (without touching pre-installed torch/numpy)
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "einops",
            "reformer-pytorch",
            "local-attention",
            "PyWavelets",
            "sktime",
            "datasets",
            "huggingface_hub",
            "patool",
            "wandb",
        ]
    )

    # 1. Run full unit & synthetic end-to-end test suite
    run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=REPO_DIR)

    # 2. Backward-compatibility CLI parse check on my_train.py & my_AE.py
    run([sys.executable, "my_train.py", "--help"], cwd=REPO_DIR)
    run([sys.executable, "my_AE.py", "--help"], cwd=REPO_DIR)

    if not RUN_PILOT:
        (WORK_ROOT / "verify_status.txt").write_text("UNIT_TESTS_PASSED\n")
        print("RUN_PILOT=False; unit tests passed cleanly.", flush=True)
        return

    # 3. Download ETTh1 dataset only (fast, ~2s)
    run(
        [
            sys.executable,
            "-c",
            'from download_datasets import download_and_save; download_and_save("ETTh1", "./dataset/ETT-small/ETTh1.csv")',
        ],
        cwd=REPO_DIR,
    )

    ae_path = "./checkpoints/AutoEncoder_MLP_MAE_ETTh1_AE_ETTh1_ftM_sl24_dm32_dff64_lradj0_Exp-sl24-lr0.0005-500-32bs_0/checkpoint.pth"
    assert os.path.exists(ae_path), f"Missing AE checkpoint: {ae_path}"

    gpu_type_arg = "cuda" if torch.cuda.is_available() else "cpu"

    # 4. Train Stage-2 LatentTSF DLinear on ETTh1 (pred_len=96)
    run(
        [
            sys.executable,
            "-u",
            "my_train.py",
            "--gpu_type", gpu_type_arg,
            "--task_name", "long_term_forecast",
            "--is_training", "1",
            "--model_id", "Latent_DLinear_ETTh1_pl96",
            "--model", "DLinear",
            "--data", "ETTh1",
            "--root_path", "./dataset/ETT-small/",
            "--data_path", "ETTh1.csv",
            "--features", "M",
            "--use_norm", "1",
            "--seq_len", "720",
            "--label_len", "0",
            "--pred_len", "96",
            "--step", "1",
            "--enc_in", "7",
            "--dec_in", "7",
            "--c_out", "7",
            "--d_model", "32",
            "--d_ff", "64",
            "--e_layers", "2",
            "--d_layers", "1",
            "--n_heads", "4",
            "--dropout", "0.1",
            "--train_epochs", str(STAGE2_EPOCHS),
            "--batch_size", "256",
            "--learning_rate", "0.0003",
            "--patience", "5",
            "--seed", "42",
            "--use_lradj", "1",
            "--lradj", "cosine",
            "--use_latent",
            "--encoder_type", "AE",
            "--ae_type", "MLP",
            "--ae_loss", "MAE",
            "--autoencoder_path", ae_path,
            "--load_pretrained_ae", "1",
            "--freeze_encoder",
            "--freeze_decoder",
            "--mse_weight", "10.0",
            "--cosine_weight", "15.0",
            "--perceptual_weight", "0.0",
            "--reconstruction_weight", "0.0",
            "--num_workers", "2",
            "--des", "Pilot",
            "--itr", "1",
            "--result_csv", "stage2_result.csv",
            "--result_txt", "result/stage2_result.txt",
        ],
        cwd=REPO_DIR,
    )

    ckpts = sorted(
        glob.glob("./checkpoints/LatentV20_AE_MAE_long_term_forecast_Latent_DLinear_ETTh1_pl96_*/checkpoint.pth"),
        key=os.path.getmtime,
    )
    assert ckpts, "Stage-2 checkpoint was not saved!"
    forecaster_ckpt = ckpts[-1]
    print(f"Using Stage-2 checkpoint: {forecaster_ckpt}", flush=True)

    # 5. Stage-3 Pilot Matrix on ETTh1 + DLinear (pred_len=96)
    base_stage3_args = [
        sys.executable, "-u", "my_train_adapter.py",
        "--gpu_type", gpu_type_arg,
        "--task_name", "long_term_forecast",
        "--is_training", "1",
        "--model_id", "LatentAdaY_DLinear_ETTh1_pl96",
        "--model", "DLinear",
        "--data", "ETTh1",
        "--root_path", "./dataset/ETT-small/",
        "--data_path", "ETTh1.csv",
        "--features", "M",
        "--use_norm", "1",
        "--seq_len", "720",
        "--label_len", "0",
        "--pred_len", "96",
        "--step", "1",
        "--enc_in", "7",
        "--dec_in", "7",
        "--c_out", "7",
        "--d_model", "32",
        "--d_ff", "64",
        "--batch_size", "256",
        "--seed", "42",
        "--use_latent",
        "--encoder_type", "AE",
        "--ae_type", "MLP",
        "--ae_loss", "MAE",
        "--autoencoder_path", ae_path,
        "--forecaster_path", forecaster_ckpt,
        "--adapter_delta", "0.1",
        "--adapter_rank", "32",
        "--adapter_lr", "0.0001",
        "--adapter_epochs", "20",
        "--adapter_patience", "5",
        "--num_workers", "2",
        "--cache_latents",
        "--online",
        "--adapter_result_csv", "adapter_results.csv",
        "--adapter_result_txt", "result/adapter_result.txt",
    ]

    pilot_runs = [
        # Principled Latent-AdaY (Hybrid) + pre-diagnostics
        ["--adapter_type", "latent_aday", "--adapter_form", "mul", "--obs_weight", "1.0", "--lambda_z", "0.1", "--pre_diagnostics", "--des", "Hybrid_lz0.1"],
        # Pure Obs loss ablation (lambda_z = 0)
        ["--adapter_type", "latent_aday", "--adapter_form", "mul", "--obs_weight", "1.0", "--lambda_z", "0.0", "--des", "PureObs_lz0"],
        # Pure Latent loss ablation (obs_weight = 0)
        ["--adapter_type", "latent_aday", "--adapter_form", "mul", "--obs_weight", "0.0", "--lambda_z", "1.0", "--des", "PureLatent"],
        # Capacity-matched Obs-AdaY baseline
        ["--adapter_type", "obs_aday", "--adapter_form", "add", "--obs_weight", "1.0", "--lambda_z", "0.0", "--des", "ObsAdaY"],
        # Capacity-matched Latent->Obs-AdaY theoretical DPI control
        ["--adapter_type", "latent_to_obs_aday", "--adapter_form", "add", "--obs_weight", "1.0", "--lambda_z", "0.0", "--des", "LatentToObsAdaY"],
        # Negative controls (Null hypothesis verification)
        ["--adapter_type", "latent_aday", "--adapter_form", "mul", "--obs_weight", "1.0", "--lambda_z", "0.1", "--control_mode", "random_noise", "--des", "CtrlNoise"],
        ["--adapter_type", "latent_aday", "--adapter_form", "mul", "--obs_weight", "1.0", "--lambda_z", "0.1", "--control_mode", "shuffled_target", "--des", "CtrlShuffled"],
    ]

    for extra in pilot_runs:
        run(base_stage3_args + extra, cwd=REPO_DIR)

    # Copy key outputs to /kaggle/working root so `kaggle kernels output` fetches them cleanly
    for fname in ("stage2_result.csv", "adapter_results.csv"):
        src = REPO_DIR / fname
        if src.exists():
            shutil.copy2(src, WORK_ROOT / fname)

    for txt_name in ("stage2_result.txt", "adapter_result.txt"):
        src = REPO_DIR / "result" / txt_name
        if src.exists():
            shutil.copy2(src, WORK_ROOT / txt_name)

    diag_files = list((REPO_DIR / "result").rglob("diagnostics.json"))
    if diag_files:
        shutil.copy2(diag_files[0], WORK_ROOT / "diagnostics.json")

    (WORK_ROOT / "verify_status.txt").write_text("ALL_CHECKS_AND_PILOT_PASSED\n")
    print("\n=== ALL UNIT TESTS AND ETTh1 PILOT COMPLETED SUCCESSFULLY ===", flush=True)


if __name__ == "__main__":
    main()
