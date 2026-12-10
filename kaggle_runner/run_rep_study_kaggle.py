"""
Kaggle GPU runner for the Two-Part LatentTSF Representation-Learning Critique:
  - Part 1: Zero-training structural audit across 6 shipped AEs
            (ETTh1, ETTh2, exchange_rate, weather, electricity, traffic).
  - Part 2: Controlled 8-variant end-to-end ablation ladder (P0 -> P6) across
            5 datasets and 9 (dataset, backbone, horizon) settings (72 runs).

Writes incremental and final JSON + Markdown summary reports to /kaggle/working/.
"""

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

DATASET_INPUT_SLUG = globals().get("DATASET_INPUT_SLUG", "latenttsf-rep-critique-code")
STAGE2_EPOCHS = globals().get("STAGE2_EPOCHS", 50)

WORK_ROOT = Path("/kaggle/working")
REPO_DIR = Path("/tmp/LatentTSF_RepCritique")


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
    },
    "ETTh2": {
        "hf_name": "ETTh2",
        "data_name": "ETTh2",
        "root_path": "./dataset/ETT-small/",
        "data_path": "ETTh2.csv",
        "enc_in": 7,
        "d_model": 64,
        "d_ff": 128,
        "ae_path": "./checkpoints/AutoEncoder_MLP_MAE_ETTh2_AE_ETTh2_ftM_sl24_dm64_dff128_lradj0_Exp-sl24-lr0.0005-500-32bs_0/checkpoint.pth",
        "batch_size": 256,
        "lr": 0.0003,
        "accum_steps": 1,
        "step": 1,
    },
    "exchange_rate": {
        "hf_name": "exchange_rate",
        "data_name": "custom",
        "root_path": "./dataset/exchange_rate/",
        "data_path": "exchange_rate.csv",
        "enc_in": 8,
        "d_model": 128,
        "d_ff": 256,
        "ae_path": "./checkpoints/AutoEncoder_MLP_MAE_exchange_rate_AE_custom_ftM_sl24_dm128_dff256_lradj0_Exp-sl24-lr0.0005-500-32bs_0/checkpoint.pth",
        "batch_size": 256,
        "lr": 0.001,
        "accum_steps": 1,
        "step": 1,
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
    },
}

AUDIT_DATASETS = ["ETTh1", "ETTh2", "exchange_rate", "weather", "electricity", "traffic"]

ABLATION_PLAN = [
    ("ETTh1", [("DLinear", 96), ("DLinear", 336), ("iTransformer", 96)]),
    ("ETTh2", [("DLinear", 96), ("iTransformer", 96)]),
    ("exchange_rate", [("DLinear", 96)]),
    ("weather", [("DLinear", 96), ("iTransformer", 96)]),
    ("traffic", [("DLinear", 96)]),
]


def run_cmd(cmd, cwd=None):
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=cwd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (exit {res.returncode}): {' '.join(cmd)}")


def locate_input_repo() -> Path:
    for c in (
        Path(f"/kaggle/input/{DATASET_INPUT_SLUG}/repo"),
        Path(f"/kaggle/input/{DATASET_INPUT_SLUG}"),
    ):
        if (c / "rep_learning_audit.py").exists():
            return c
    for p in Path("/kaggle/input").rglob("rep_learning_audit.py"):
        return p.parent
    raise FileNotFoundError("Could not locate mounted LatentTSF repo with rep_learning_audit.py")


def format_audit_markdown(audits: list[dict]) -> str:
    lines = [
        "# Part 1: Structural Representation-Learning Audit of Official LatentTSF",
        "",
        "## Audit A — The Positive-Orthant TTC Illusion (Raw Obs vs. Untrained Random ReLU MLP vs. Official Pretrained AE)",
        "",
        "| Dataset (C→D) | Obs TTC | RandReLU TTC (unc / rand-pair / cen) | Official AE TTC (unc / rand-pair / cen) | ERank_cen (Obs / Rand / Off) | Off Dead% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for a in audits:
        obs = a["audit_A_geometry_and_ttc_illusion"]["raw_obs"]
        rnd = a["audit_A_geometry_and_ttc_illusion"]["untrained_random_relu_mlp"]
        off = a["audit_A_geometry_and_ttc_illusion"]["official_pretrained_ae"]
        lines.append(
            f"| {a['dataset']} ({a['C']}→{a['D']}) | {obs['ttc_uncentered']:.3f} | "
            f"{rnd['ttc_uncentered']:.3f} / {rnd['random_pair_cos_uncentered']:.3f} / {rnd['ttc_centered_self']:.3f} | "
            f"{off['ttc_uncentered']:.3f} / {off['random_pair_cos_uncentered']:.3f} / {off['ttc_centered_self']:.3f} | "
            f"{obs['erank_centered']:.1f} / {rnd['erank_centered']:.1f} / {off['erank_centered']:.1f} | "
            f"{off['frac_dead_channels']*100:.1f}% |"
        )

    lines += [
        "",
        "## Audit B — Non-Stationarity & OOD AE Reconstruction Collapse (Train vs. Val vs. Test)",
        "",
        "| Dataset | Train MSE | Val MSE | Test MSE | Test/Train Ratio | Test Mean Drift (σ) | Shift +2σ Recon MSE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for a in audits:
        b = a["audit_B_nonstationarity_and_ood_recon"]
        lines.append(
            f"| {a['dataset']} | {b['train_recon']['mse']:.5f} | {b['val_recon']['mse']:.5f} | "
            f"{b['test_recon']['mse']:.5f} | **{b['test_over_train_mse_ratio']:.2f}x** | "
            f"{b['test_mean_abs_drift_in_train_stds']:.2f} (max {b['test_max_channel_drift_in_train_stds']:.2f}) | "
            f"{b['covariate_shift_sensitivity_mse']['shift_plus_2.0std_mse']:.4f} |"
        )

    lines += [
        "",
        "## Audit C — Intrinsic Koopman Linear Predictability (Test Obs MSE at τ = 1, 24, 96)",
        "",
        "| Dataset | τ=1 (ObsLin / RandReLU / OffKoopDec) | τ=24 (ObsLin / RandReLU / OffKoopDec) | τ=96 (ObsLin / RandReLU / OffKoopDec) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for a in audits:
        c = a["audit_C_koopman_linear_predictability"]
        t1, t24, t96 = c["tau_1"], c["tau_24"], c["tau_96"]
        lines.append(
            f"| {a['dataset']} | "
            f"{t1['obs_linear_mse']:.4f} / {t1['untrained_random_relu_lift_mse']:.4f} / {t1['official_ae_koopman_then_decode_mse']:.4f} | "
            f"{t24['obs_linear_mse']:.4f} / {t24['untrained_random_relu_lift_mse']:.4f} / {t24['official_ae_koopman_then_decode_mse']:.4f} | "
            f"{t96['obs_linear_mse']:.4f} / {t96['untrained_random_relu_lift_mse']:.4f} / {t96['official_ae_koopman_then_decode_mse']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def format_ablation_markdown(suites: list[dict]) -> str:
    lines = [
        "# Part 2: End-to-End Representation Pipeline Ablation Ladder (P0 → P6)",
        "",
        "## Stage-1 AutoEncoder Geometry Comparison (Test Split, H=96)",
        "",
        "| Dataset | AE Variant | Target Recon MSE | Dead% | κ(J_D) med | TTC (unc / cen) | ERank_cen |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in suites:
        if "error" in s:
            continue
        for ae_name, snap in s["ae_snapshots"].items():
            lines.append(
                f"| {s['dataset']} | {ae_name} | {snap['test_target_recon_mse']:.5f} | "
                f"{snap['dead_channel_frac']*100:.1f}% | {snap['jacobian_cond_median']:.2f} | "
                f"{snap['ttc_uncentered']:.3f} / {snap['ttc_centered']:.3f} | {snap['erank_centered']:.1f} |"
            )

    lines += [
        "",
        "## Stage-2 Forecasting Test MSE (and MAE) Across the 8-Step Single-Variable Ladder",
        "",
        "| Task (Dataset / Model / H) | P0 Raw | P0 RevIN | P1 Official | P2 NoCos | P3 JacMetric | P4 IsoFull | P5 EquivState | P6 KoopmanCausal |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in suites:
        if "error" in s:
            continue
        for t in s["tasks"]:
            vmap = {v["variant"]: v for v in t["variants"]}
            best_mse = min(v["mse"] for v in t["variants"])

            def _fmt(k):
                v = vmap[k]
                cell = f"{v['mse']:.4f} ({v['mae']:.4f})"
                return f"**{cell}**" if abs(v["mse"] - best_mse) < 1e-6 else cell

            lines.append(
                f"| {t['dataset']} / {t['model']} / {t['pred_len']} | "
                + " | ".join(_fmt(k) for k in [
                    "P0_RawObs",
                    "P0_RawObs_RevIN",
                    "P1_Official_Latent",
                    "P2_NoCosBias",
                    "P3_JacMetric",
                    "P4_IsoFullAE",
                    "P5_EquivStateAE",
                    "P6_KoopmanCausalAE",
                ])
                + " |"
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
    sys.path.insert(0, str(REPO_DIR))

    import torch
    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    run_cmd(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "einops", "reformer-pytorch", "local-attention",
            "PyWavelets", "sktime", "datasets", "huggingface_hub", "patool", "wandb",
        ]
    )

    gpu_type = "cuda" if torch.cuda.is_available() else "cpu"

    # Download all 6 datasets
    from download_datasets import download_and_save
    for ds_key in AUDIT_DATASETS:
        cfg = DATASET_CONFIGS[ds_key]
        download_and_save(cfg["hf_name"], os.path.join(cfg["root_path"], cfg["data_path"]))

    # --- PART 1: Structural Representation-Learning Audit ---
    print("\n================ RUNNING PART 1: STRUCTURAL AE AUDIT ================", flush=True)
    from rep_learning_audit import run_audit_for_dataset

    audits = []
    for ds_key in AUDIT_DATASETS:
        print(f"[Audit] {ds_key}...", flush=True)
        aud = run_audit_for_dataset(ds_key, DATASET_CONFIGS[ds_key], gpu_type=gpu_type)
        audits.append(aud)

    (WORK_ROOT / "part1_audit.json").write_text(json.dumps(audits, indent=2))
    md_audit = format_audit_markdown(audits)
    (WORK_ROOT / "part1_audit.md").write_text(md_audit)
    print("\n" + md_audit, flush=True)

    # --- PART 2: End-to-End Representation Pipeline Ablations ---
    print("\n================ RUNNING PART 2: P0 -> P6 ABLATION LADDER ================", flush=True)
    from run_rep_ablation import run_dataset_ablation_suite

    suites = []
    for ds_key, tasks in ABLATION_PLAN:
        try:
            suite_res = run_dataset_ablation_suite(
                ds_key=ds_key,
                cfg=DATASET_CONFIGS[ds_key],
                tasks=tasks,
                stage2_epochs=STAGE2_EPOCHS,
                gpu_type=gpu_type,
            )
            suites.append(suite_res)
        except Exception as exc:
            print(f"[ERROR] Suite {ds_key} failed: {exc}", flush=True)
            traceback.print_exc()
            suites.append({"dataset": ds_key, "error": str(exc)})

        # Save incremental progress after every dataset
        (WORK_ROOT / "part2_ablations.json").write_text(json.dumps(suites, indent=2))
        (WORK_ROOT / "part2_ablations.md").write_text(format_ablation_markdown(suites))

    md_abl = format_ablation_markdown(suites)
    print("\n" + md_abl, flush=True)
    print(f"\n=== ALL AUDITS AND ABLATIONS COMPLETED IN {(time.time() - t0)/60:.2f} min ===", flush=True)
    (WORK_ROOT / "study_status.txt").write_text("REP_LEARNING_STUDY_COMPLETE\n")


if __name__ == "__main__":
    main()
