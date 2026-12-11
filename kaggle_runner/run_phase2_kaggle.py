"""
Kaggle GPU runner for Phase 2 Unified Synthesis Verification.
Executes in ~3-5 minutes on GPU thanks to vectorized unfold + pre-cached latents.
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
ONLY_DATASETS = globals().get("ONLY_DATASETS", None)

WORK_ROOT = Path("/kaggle/working")
REPO_DIR = Path("/tmp/LatentTSF_Phase2")


def locate_input_repo() -> Path:
    for c in (
        Path(f"/kaggle/input/{DATASET_INPUT_SLUG}/repo"),
        Path(f"/kaggle/input/{DATASET_INPUT_SLUG}"),
    ):
        if (c / "run_phase2_synthesis.py").exists():
            return c
    for p in Path("/kaggle/input").rglob("run_phase2_synthesis.py"):
        return p.parent
    raise FileNotFoundError("Could not locate mounted repo with run_phase2_synthesis.py")


def format_phase2_md(suites: list[dict]) -> str:
    lines = [
        "# Phase 2 Synthesis: Shift-Equivariant Skip-Isometric & Causal-Koopman State Spaces",
        "",
        "## Stage-1 Synthesis AutoEncoder Geometry (Test Split, H=96)",
        "",
        "| Dataset | AE Variant | Target Recon MSE | Dead% | κ(J_D) med | TTC (unc / cen) | ERank_cen |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in suites:
        if "error" in s:
            continue
        for ae_name, sn in s["ae_snapshots"].items():
            lines.append(
                f"| {s['dataset']} | {ae_name} | {sn['test_target_recon_mse']:.6f} | "
                f"{sn['dead_channel_frac']*100:.1f}% | {sn['jacobian_cond_median']:.2f} | "
                f"{sn['ttc_uncentered']:.3f} / {sn['ttc_centered']:.3f} | {sn['erank_centered']:.1f} |"
            )

    v_order = [
        "P0_RawObs",
        "P0_RawObs_Shift",
        "P1_Official_Latent",
        "S1_ShiftSkipIso_DenseMSE",
        "S2_ShiftSkipIso_DenseBal",
        "S3_ShiftSkipKoopman_DenseBal",
    ]
    lines += [
        "",
        "## End-to-End Test MSE (and MAE) Across All 9 Benchmark Settings",
        "",
        "| Task (Dataset / Model / H) | P0 Raw | P0 Shift | P1 Official | S1 ShiftSkipIso (DenseMSE) | S2 ShiftSkipIso (DenseBal) | S3 ShiftSkipKoopman (DenseBal) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in suites:
        if "error" in s:
            continue
        for t in s["tasks"]:
            vmap = {v["variant"]: v for v in t["variants"]}
            best = min(v["mse"] for v in t["variants"])

            def _f(k):
                v = vmap[k]
                c = f"{v['mse']:.4f} ({v['mae']:.4f})"
                return f"**{c}**" if abs(v["mse"] - best) < 1e-6 else c

            lines.append(f"| {t['dataset']} / {t['model']} / {t['pred_len']} | " + " | ".join(_f(k) for k in v_order) + " |")
    return "\n".join(lines) + "\n"


def main():
    t0 = time.time()
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    src_repo = locate_input_repo()
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    shutil.copytree(src_repo, REPO_DIR)
    os.chdir(REPO_DIR)
    sys.path.insert(0, str(REPO_DIR))

    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "einops", "reformer-pytorch", "local-attention",
            "PyWavelets", "sktime", "datasets", "huggingface_hub", "patool", "wandb",
        ],
        check=True,
    )

    import torch
    gpu_type = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"PyTorch: {torch.__version__} | device: {gpu_type}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    from download_datasets import download_and_save
    from kaggle_runner.run_rep_study_kaggle import ABLATION_PLAN, DATASET_CONFIGS
    from run_phase2_synthesis import run_phase2_dataset

    active_plan = [
        (ds_key, tasks) for ds_key, tasks in ABLATION_PLAN
        if ONLY_DATASETS is None or ds_key in ONLY_DATASETS
    ]
    for ds_key, _ in active_plan:
        cfg = DATASET_CONFIGS[ds_key]
        download_and_save(cfg["hf_name"], os.path.join(cfg["root_path"], cfg["data_path"]))

    suites = []
    for ds_key, tasks in active_plan:
        try:
            res = run_phase2_dataset(ds_key, DATASET_CONFIGS[ds_key], tasks, stage2_epochs=STAGE2_EPOCHS, gpu_type=gpu_type)
            suites.append(res)
        except Exception as exc:
            print(f"[ERROR] {ds_key}: {exc}", flush=True)
            traceback.print_exc()
            suites.append({"dataset": ds_key, "error": str(exc)})
        (WORK_ROOT / "phase2_synthesis.json").write_text(json.dumps(suites, indent=2))
        (WORK_ROOT / "phase2_synthesis.md").write_text(format_phase2_md(suites))

    md = format_phase2_md(suites)
    print("\n" + md, flush=True)
    print(f"\n=== PHASE 2 COMPLETED IN {(time.time() - t0)/60:.2f} min ===", flush=True)
    (WORK_ROOT / "phase2_status.txt").write_text("PHASE2_COMPLETE\n")


if __name__ == "__main__":
    main()
