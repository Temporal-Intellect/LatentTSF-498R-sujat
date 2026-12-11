"""
Kaggle GPU runner for Phase 4 Energy-Calibrated Unified Architecture (UniLatentAE)
across ALL 5 datasets / 9 tasks (ETTh1, ETTh2, exchange_rate, weather, traffic).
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
REPO_DIR = Path("/tmp/LatentTSF_Phase4")

PHASE4_PLAN = [
    ("ETTh1", [("DLinear", 96), ("DLinear", 336), ("iTransformer", 96)]),
    ("ETTh2", [("DLinear", 96), ("iTransformer", 96)]),
    ("exchange_rate", [("DLinear", 96)]),
    ("weather", [("DLinear", 96), ("iTransformer", 96)]),
    ("traffic", [("DLinear", 96)]),
]


def locate_input_repo() -> Path:
    for c in (
        Path(f"/kaggle/input/{DATASET_INPUT_SLUG}/repo"),
        Path(f"/kaggle/input/{DATASET_INPUT_SLUG}"),
    ):
        if (c / "run_phase4_unified.py").exists():
            return c
    for p in Path("/kaggle/input").rglob("run_phase4_unified.py"):
        return p.parent
    raise FileNotFoundError("Could not locate mounted repo with run_phase4_unified.py")


def format_phase4_md(suites: list[dict]) -> str:
    lines = [
        "# Phase 4: Energy-Calibrated Unified Latent Pipeline (`UniLatentAE`, All 5 Datasets / 9 Tasks)",
        "",
        "## Stage-1 Geometry (Test Split, H=96)",
        "",
        "| Dataset | AE Variant | Target Recon MSE | Dead% | κ(J_D) | TTC (unc / cen) | ERank_cen | Test AuxE/SigE | Aux Scale |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in suites:
        if "error" in s:
            continue
        for k, sn in s["ae_snapshots"].items():
            lines.append(
                f"| {s['dataset']} | {k} | {sn['test_target_recon_mse']:.2e} | "
                f"{sn['dead_channel_frac']*100:.1f}% | {sn['jacobian_cond_median']:.2f} | "
                f"{sn['ttc_uncentered']:.3f} / {sn['ttc_centered']:.3f} | **{sn['erank_centered']:.1f}** | "
                f"{sn['test_aux_energy_ratio']:.3f} | {sn['aux_scale']:.3f} |"
            )

    v_order = [
        "P0_RawObs",
        "P1_Official_Latent",
        "U1_UniLatent_g05",
        "U2_UniLatent_g10",
        "U3_UniLatent_g10_MSE",
        "U4_UniLatent_g14",
    ]
    lines += [
        "",
        "## Stage-2 Forecasting Results Across All 9 Tasks (Test MSE / MAE)",
        "",
        "| Task (Dataset / Model / H) | P0 Raw | P1 Official | U1 (γ=0.5, Cos) | U2 (γ=1.0, Cos) | U3 (γ=1.0, MSE) | U4 (γ=1.41, Cos) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    all_tasks = []
    for s in suites:
        if "error" in s:
            continue
        for t in s["tasks"]:
            all_tasks.append(t)
            vmap = {v["variant"]: v for v in t["variants"]}
            best = min(v["mse"] for v in t["variants"])

            def _f(k):
                v = vmap[k]
                c = f"{v['mse']:.4f} ({v['mae']:.4f})"
                return f"**{c}**" if abs(v["mse"] - best) < 1e-6 else c

            lines.append(f"| {t['dataset']} / {t['model']} / {t['pred_len']} | " + " | ".join(_f(k) for k in v_order) + " |")

    if all_tasks:
        n_t = len(all_tasks)
        means = {}
        rels = {}
        wins_p0, wins_p1 = {}, {}
        for k in v_order:
            mses = [next(v["mse"] for v in t["variants"] if v["variant"] == k) for t in all_tasks]
            maes = [next(v["mae"] for v in t["variants"] if v["variant"] == k) for t in all_tasks]
            p0s = [next(v["mse"] for v in t["variants"] if v["variant"] == "P0_RawObs") for t in all_tasks]
            p1s = [next(v["mse"] for v in t["variants"] if v["variant"] == "P1_Official_Latent") for t in all_tasks]
            means[k] = (sum(mses) / n_t, sum(maes) / n_t)
            rels[k] = 100.0 * sum((m - p1) / p1 for m, p1 in zip(mses, p1s)) / n_t
            wins_p0[k] = sum(1 for m, p0 in zip(mses, p0s) if m < p0 - 1e-6)
            wins_p1[k] = sum(1 for m, p1 in zip(mses, p1s) if m < p1 - 1e-6)

        best_mean = min(v[0] for v in means.values())

        def _fm(k):
            c = f"{means[k][0]:.4f} ({means[k][1]:.4f})"
            return f"**{c}**" if abs(means[k][0] - best_mean) < 1e-6 else c

        lines.append(f"| **{n_t}-Task Mean** | " + " | ".join(_fm(k) for k in v_order) + " |")
        lines.append("| **Mean Rel. MSE vs. P1** | " + " | ".join(f"{rels[k]:+.2f}%" for k in v_order) + " |")
        lines.append(
            f"| **Wins vs. P0 / P1 (of {n_t})** | "
            + " | ".join(f"{wins_p0[k]}/{wins_p1[k]}" for k in v_order)
            + " |"
        )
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
    from kaggle_runner.run_rep_study_kaggle import DATASET_CONFIGS
    from run_phase4_unified import run_phase4_dataset

    plan = PHASE4_PLAN
    if ONLY_DATASETS:
        plan = [(ds, ts) for ds, ts in PHASE4_PLAN if ds in set(ONLY_DATASETS)]

    for ds_key, _ in plan:
        cfg = DATASET_CONFIGS[ds_key]
        download_and_save(cfg["hf_name"], os.path.join(cfg["root_path"], cfg["data_path"]))

    suites = []
    for ds_key, tasks in plan:
        try:
            res = run_phase4_dataset(
                ds_key, DATASET_CONFIGS[ds_key], tasks, stage2_epochs=STAGE2_EPOCHS, gpu_type=gpu_type
            )
            suites.append(res)
        except Exception as exc:
            print(f"[ERROR] {ds_key}: {exc}", flush=True)
            traceback.print_exc()
            suites.append({"dataset": ds_key, "error": str(exc)})
        (WORK_ROOT / "phase4_unified.json").write_text(json.dumps(suites, indent=2))
        (WORK_ROOT / "phase4_unified.md").write_text(format_phase4_md(suites))

    md = format_phase4_md(suites)
    print("\n" + md, flush=True)
    print(f"\n=== PHASE 4 COMPLETED IN {(time.time() - t0)/60:.2f} min ===", flush=True)
    (WORK_ROOT / "phase4_status.txt").write_text("PHASE4_COMPLETE\n")


if __name__ == "__main__":
    main()
