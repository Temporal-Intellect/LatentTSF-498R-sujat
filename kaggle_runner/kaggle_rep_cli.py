#!/usr/bin/env python3
"""
Local stdlib-only CLI helper to push, monitor, and pull the Two-Part LatentTSF
Representation-Learning Critique (Audit + P0..P6 Ablations) on Kaggle GPU.

Usage:
    python3 kaggle_runner/kaggle_rep_cli.py --push
    python3 kaggle_runner/kaggle_rep_cli.py --status
    python3 kaggle_runner/kaggle_rep_cli.py --pull <output_dir>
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
RUNNER_SCRIPT = Path(__file__).resolve().parent / "run_rep_study_kaggle.py"

DATASET_SLUG = "latenttsf-rep-critique-code"
KERNEL_SLUG = "latenttsf-representation-learning-critique"
KERNEL_TITLE = "LatentTSF Representation Learning Critique"
STAGE_DS_DIR = Path("/tmp/kaggle_latent_rep_ds")
STAGE_KERNEL_DIR = Path("/tmp/kaggle_latent_rep_kernel")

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


def find_kaggle_bin() -> str:
    kaggle_bin = shutil.which("kaggle")
    if kaggle_bin:
        return kaggle_bin
    candidate = Path.home() / ".local" / "bin" / "kaggle"
    if candidate.exists():
        return str(candidate)
    raise RuntimeError("`kaggle` CLI not found in PATH or ~/.local/bin/kaggle.")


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

    raise RuntimeError("Could not determine Kaggle username automatically. Pass --username <user>.")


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
    code_dst = STAGE_DS_DIR / "repo"

    def ignore_fn(_directory, entries):
        return [
            e for e in entries
            if e in EXCLUDE_DIRS or any(e.endswith(sfx) for sfx in EXCLUDE_SUFFIXES)
        ]

    shutil.copytree(REPO_ROOT, code_dst, ignore=ignore_fn)
    meta = {
        "title": "LatentTSF Representation Learning Critique Code",
        "id": f"{username}/{DATASET_SLUG}",
        "licenses": [{"name": "MIT"}],
    }
    (STAGE_DS_DIR / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    return STAGE_DS_DIR


def push_dataset(kaggle_bin: str, username: str) -> None:
    ds_dir = stage_dataset(username)
    ds_ref = f"{username}/{DATASET_SLUG}"

    probe = run_cmd([kaggle_bin, "datasets", "status", ds_ref], check=False, capture=True)
    if probe.returncode == 0 and "404" not in (probe.stdout or "") and "Not Found" not in (probe.stdout or "") and "403" not in (probe.stdout or ""):
        run_cmd(
            [
                kaggle_bin, "datasets", "version",
                "-p", str(ds_dir),
                "-m", f"Update LatentTSF rep-learning critique ({time.strftime('%Y-%m-%d %H:%M:%S')})",
                "--dir-mode", "zip",
            ]
        )
    else:
        run_cmd([kaggle_bin, "datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"])

    print("Waiting for Kaggle dataset to become ready...")
    for _ in range(24):
        st = run_cmd([kaggle_bin, "datasets", "status", ds_ref], check=False, capture=True)
        if "ready" in (st.stdout or "").strip().lower():
            print("Kaggle dataset is ready.")
            return
        time.sleep(5)
    print("Warning: dataset status did not report 'ready' within 120s; proceeding.")


def push_kernel(
    kaggle_bin: str,
    username: str,
    stage2_epochs: int,
    enable_gpu: bool = True,
    runner_script: Path = RUNNER_SCRIPT,
    kernel_slug: str = KERNEL_SLUG,
    kernel_title: str = KERNEL_TITLE,
    only_datasets: list[str] | None = None,
) -> None:
    if STAGE_KERNEL_DIR.exists():
        shutil.rmtree(STAGE_KERNEL_DIR)
    STAGE_KERNEL_DIR.mkdir(parents=True, exist_ok=True)

    script_src = Path(runner_script).read_text()
    header = (
        f"STAGE2_EPOCHS = {int(stage2_epochs)}\n"
        f"DATASET_INPUT_SLUG = {DATASET_SLUG!r}\n"
    )
    if only_datasets:
        header += f"ONLY_DATASETS = {list(only_datasets)!r}\n"
    header += "\n"
    code_filename = Path(runner_script).name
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
    (STAGE_KERNEL_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    run_cmd([kaggle_bin, "kernels", "push", "-p", str(STAGE_KERNEL_DIR)])


def main():
    p = argparse.ArgumentParser(description="Push/status/pull LatentTSF Representation-Learning Critique on Kaggle.")
    p.add_argument("--push", action="store_true")
    p.add_argument("--kernel-only", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--stage2-epochs", type=int, default=50)
    p.add_argument("--script", type=str, default=str(RUNNER_SCRIPT))
    p.add_argument("--kernel-slug", type=str, default=KERNEL_SLUG)
    p.add_argument("--kernel-title", type=str, default=KERNEL_TITLE)
    p.add_argument("--only-datasets", type=str, nargs="+", default=None)
    p.add_argument("--status", action="store_true")
    p.add_argument("--pull", type=str, default=None)
    p.add_argument("--username", type=str, default=None)
    args = p.parse_args()

    kaggle_bin = find_kaggle_bin()
    username = get_kaggle_username(kaggle_bin, explicit_username=args.username)
    kernel_ref = f"{username}/{args.kernel_slug}"

    if args.push:
        if not args.kernel_only:
            push_dataset(kaggle_bin, username)
        push_kernel(
            kaggle_bin,
            username,
            stage2_epochs=args.stage2_epochs,
            enable_gpu=(not args.cpu),
            runner_script=Path(args.script),
            kernel_slug=args.kernel_slug,
            kernel_title=args.kernel_title,
            only_datasets=args.only_datasets,
        )
    if args.status:
        run_cmd([kaggle_bin, "kernels", "status", kernel_ref])
    if args.pull:
        out_dir = Path(args.pull)
        out_dir.mkdir(parents=True, exist_ok=True)
        run_cmd([kaggle_bin, "kernels", "output", kernel_ref, "-p", str(out_dir)])
    if not (args.push or args.status or args.pull):
        p.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
