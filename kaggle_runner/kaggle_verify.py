#!/usr/bin/env python3
"""
Local stdlib-only helper for running LatentTSF Principled Latent-AdaY
verification (unit tests + ETTh1/DLinear GPU pilot) on Kaggle via the
authenticated `kaggle` CLI.

Stages temporary bundles in /tmp so the git repository stays clean and
no credentials or usernames are ever committed.

Usage:
    python3 kaggle_runner/kaggle_verify.py --push [--unit-only]
    python3 kaggle_runner/kaggle_verify.py --status
    python3 kaggle_runner/kaggle_verify.py --pull /tmp/kaggle_latent_aday_out
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER_SCRIPT = Path(__file__).resolve().parent / "run_on_kaggle.py"

DATASET_SLUG = "latenttsf-aday-code"
KERNEL_SLUG = "latenttsf-principled-latent-aday-verify"
STAGE_DS_DIR = Path("/tmp/kaggle_latent_aday_ds")
STAGE_KERNEL_DIR = Path("/tmp/kaggle_latent_aday_kernel")

EXCLUDE_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    "result",
    "dataset",
    "wandb",
    "logs",
}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".log"}


def get_kaggle_username(kaggle_bin: str, explicit_username: str | None = None) -> str:
    if explicit_username:
        return explicit_username.strip()

    for cred_path in (
        Path.home() / ".kaggle" / "kaggle.json",
        Path.home() / ".config" / "kaggle" / "kaggle.json",
    ):
        if cred_path.exists():
            with open(cred_path, "r") as f:
                data = json.load(f)
            user = data.get("username")
            if user:
                return str(user)

    user = os.environ.get("KAGGLE_USERNAME")
    if user:
        return user

    # Fallback for OAuth / ~/.kaggle/access_token auth: infer username from `kaggle kernels list --mine` or `datasets list --mine`
    for subcmd in (["kernels", "list", "--mine", "-v"], ["datasets", "list", "--mine", "-v"]):
        probe = subprocess.run(
            [kaggle_bin] + subcmd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        if probe.returncode == 0 and probe.stdout:
            lines = [ln.strip() for ln in probe.stdout.splitlines() if ln.strip()]
            for ln in lines[1:]:
                ref = ln.split(",")[0].strip()
                if "/" in ref:
                    return ref.split("/")[0]

    raise RuntimeError(
        "Could not determine Kaggle username automatically. "
        "Pass --username <your_kaggle_username> (or set KAGGLE_USERNAME)."
    )


def find_kaggle_bin() -> str:
    kaggle_bin = shutil.which("kaggle")
    if kaggle_bin:
        return kaggle_bin
    candidate = Path.home() / ".local" / "bin" / "kaggle"
    if candidate.exists():
        return str(candidate)
    raise RuntimeError("`kaggle` CLI not found in PATH or ~/.local/bin/kaggle.")


def run_cmd(cmd, check=True, capture=False):
    print(f"$ {' '.join(cmd)}")
    res = subprocess.run(
        cmd,
        check=check,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
    )
    if capture and res.stdout:
        print(res.stdout)
    return res


def stage_dataset(username: str) -> Path:
    if STAGE_DS_DIR.exists():
        shutil.rmtree(STAGE_DS_DIR)
    STAGE_DS_DIR.mkdir(parents=True, exist_ok=True)

    # Copy repo snapshot cleanly into a single zip or directory tree
    # Kaggle datasets preserve zip extraction automatically when dir-mode is zip
    code_dst = STAGE_DS_DIR / "repo"

    def ignore_fn(directory, entries):
        ignored = []
        for entry in entries:
            if entry in EXCLUDE_DIRS:
                ignored.append(entry)
            elif any(entry.endswith(sfx) for sfx in EXCLUDE_SUFFIXES):
                ignored.append(entry)
        return ignored

    shutil.copytree(REPO_ROOT, code_dst, ignore=ignore_fn)

    meta = {
        "title": "LatentTSF Principled Latent-AdaY Code",
        "id": f"{username}/{DATASET_SLUG}",
        "licenses": [{"name": "MIT"}],
    }
    with open(STAGE_DS_DIR / "dataset-metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    return STAGE_DS_DIR


def push_dataset(kaggle_bin: str, username: str) -> None:
    ds_dir = stage_dataset(username)
    ds_ref = f"{username}/{DATASET_SLUG}"

    # Check if dataset already exists
    probe = run_cmd([kaggle_bin, "datasets", "status", ds_ref], check=False, capture=True)
    if probe.returncode == 0 and "404" not in (probe.stdout or "") and "Not Found" not in (probe.stdout or ""):
        run_cmd(
            [
                kaggle_bin,
                "datasets",
                "version",
                "-p",
                str(ds_dir),
                "-m",
                f"Update LatentTSF Latent-AdaY snapshot ({time.strftime('%Y-%m-%d %H:%M:%S')})",
                "--dir-mode",
                "zip",
            ]
        )
    else:
        run_cmd(
            [
                kaggle_bin,
                "datasets",
                "create",
                "-p",
                str(ds_dir),
                "--dir-mode",
                "zip",
            ]
        )
    # Wait briefly for Kaggle dataset processing
    print("Waiting for Kaggle dataset to become ready...")
    for _ in range(24):
        st = run_cmd([kaggle_bin, "datasets", "status", ds_ref], check=False, capture=True)
        out = (st.stdout or "").strip().lower()
        if "ready" in out:
            print("Kaggle dataset is ready.")
            return
        time.sleep(5)
    print("Warning: dataset status did not report 'ready' within 120s; proceeding to kernel push.")


def push_kernel(
    kaggle_bin: str,
    username: str,
    run_pilot: bool,
    stage2_epochs: int,
    enable_gpu: bool = True,
    script_path: Path = RUNNER_SCRIPT,
    kernel_slug: str = KERNEL_SLUG,
    kernel_title: str = "LatentTSF Principled Latent-AdaY Verify",
    latent_obs_weight: float = 1.0,
    latent_lambda_z: float = 0.1,
    ae_types: list[str] | None = None,
) -> None:
    if STAGE_KERNEL_DIR.exists():
        shutil.rmtree(STAGE_KERNEL_DIR)
    STAGE_KERNEL_DIR.mkdir(parents=True, exist_ok=True)

    # Inject run configuration at top of copied kernel script
    script_src = Path(script_path).read_text()
    header = (
        f"RUN_PILOT = {bool(run_pilot)}\n"
        f"STAGE2_EPOCHS = {int(stage2_epochs)}\n"
        f"DATASET_INPUT_SLUG = {DATASET_SLUG!r}\n"
        f"LATENT_OBS_WEIGHT = {float(latent_obs_weight)}\n"
        f"LATENT_LAMBDA_Z = {float(latent_lambda_z)}\n"
    )
    if ae_types:
        header += f"AE_TYPES = {list(ae_types)!r}\n"
    header += "\n"
    code_filename = Path(script_path).name
    (STAGE_KERNEL_DIR / code_filename).write_text(header + script_src)

    meta = {
        "id": f"{username}/{kernel_slug}",
        "title": kernel_title,
        "code_file": code_filename,
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true" if enable_gpu else "false",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": [f"{username}/{DATASET_SLUG}"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    with open(STAGE_KERNEL_DIR / "kernel-metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    run_cmd([kaggle_bin, "kernels", "push", "-p", str(STAGE_KERNEL_DIR)])


def main():
    parser = argparse.ArgumentParser(description="Push/poll/pull LatentTSF Latent-AdaY Kaggle GPU verification.")
    parser.add_argument("--push", action="store_true", help="Stage dataset and push GPU kernel to Kaggle")
    parser.add_argument("--kernel-only", action="store_true", help="Push kernel without re-uploading dataset")
    parser.add_argument("--unit-only", action="store_true", help="Run unit tests only on Kaggle (skip ETTh1 pilot)")
    parser.add_argument("--cpu", action="store_true", help="Run on Kaggle CPU instead of waiting for GPU queue")
    parser.add_argument("--stage2-epochs", type=int, default=30, help="Max Stage-2 epochs for ETTh1 pilot (early stopping patience=5)")
    parser.add_argument("--status", action="store_true", help="Check status of Kaggle kernel")
    parser.add_argument("--pull", type=str, default=None, help="Download kernel outputs to the specified directory")
    parser.add_argument("--username", type=str, default=None, help="Kaggle username (auto-detected if omitted)")
    parser.add_argument("--script", type=str, default=str(RUNNER_SCRIPT), help="Path to Kaggle runner Python script")
    parser.add_argument("--kernel-slug", type=str, default=KERNEL_SLUG, help="Kaggle kernel slug")
    parser.add_argument("--kernel-title", type=str, default="LatentTSF Principled Latent-AdaY Verify", help="Kaggle kernel title (must match slug)")
    parser.add_argument("--latent-obs-weight", type=float, default=1.0, help="Injected LATENT_OBS_WEIGHT for ablation runners")
    parser.add_argument("--latent-lambda-z", type=float, default=0.1, help="Injected LATENT_LAMBDA_Z for ablation runners")
    parser.add_argument("--ae-types", type=str, nargs="+", default=None, help="Override AE_TYPES list for smooth-AE runner")
    args = parser.parse_args()

    kaggle_bin = find_kaggle_bin()
    username = get_kaggle_username(kaggle_bin, explicit_username=args.username)
    kernel_ref = f"{username}/{args.kernel_slug}"

    if args.push:
        if not args.kernel_only:
            push_dataset(kaggle_bin, username)
        push_kernel(
            kaggle_bin,
            username,
            run_pilot=(not args.unit_only),
            stage2_epochs=args.stage2_epochs,
            enable_gpu=(not args.cpu),
            script_path=Path(args.script),
            kernel_slug=args.kernel_slug,
            kernel_title=args.kernel_title,
            latent_obs_weight=args.latent_obs_weight,
            latent_lambda_z=args.latent_lambda_z,
            ae_types=args.ae_types,
        )
    if args.status:
        run_cmd([kaggle_bin, "kernels", "status", kernel_ref])
    if args.pull:
        out_dir = Path(args.pull)
        out_dir.mkdir(parents=True, exist_ok=True)
        run_cmd([kaggle_bin, "kernels", "output", kernel_ref, "-p", str(out_dir)])
    if not (args.push or args.status or args.pull):
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
