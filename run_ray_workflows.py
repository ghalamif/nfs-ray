#!/usr/bin/env python3
 

from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_LOG_DIR = REPO_ROOT / "ray_experiment_runs"
DEFAULT_DATA_ROOT = Path("/srv/nfs/kube-ray")
DEFAULT_MOUNT_SCRIPT = REPO_ROOT / "k8s" / "NFS" / "nfs-client-config.bash"

DATA_REQUIREMENTS: Tuple[Tuple[str, Path, bool], ...] = (
    ("labels.csv file", Path("labels.csv"), False),
    ("visionline directory", Path("visionline"), True),
)

EXPERIMENTS: Dict[str, Dict[str, List[str]]] = {
    "train_baseline": {
        "description": "Ray Train baseline run (ray-data-train/ray-data-train.py)",
        "command": [sys.executable, "ray-train-data/ray-data-train.py"],
        "requires_data": True,
        "pass_data_root": True,
        "pass_storage_root": True,
    },
    "train_optuna": {
        "description": "Optuna + HyperBand sweep (ray-train-data/train-test.py)",
        "command": [sys.executable, "ray-train-data/train-test.py"],
        "requires_data": True,
        "pass_data_root": True,
        "pass_storage_root": True,
    },
    "tune_grid": {
        "description": "Ray Data + Tune pipeline (ray-data-train-tune/ray-data-train-tune.py)",
        "command": [sys.executable, "ray-data-train-tune/ray-data-train-tune.py"],
        "requires_data": True,
        "pass_data_root": True,
        "pass_storage_root": True,
    },
    "tune_summary": {
        "description": "Post-process Tune outputs (ray-data-train-tune/summarize_ray_tune.py)",
        "command": [sys.executable, "ray-data-train-tune/summarize_ray_tune.py"],
        "requires_data": False,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Ray Train/Tune experiments sequentially with logging."
    )
    parser.add_argument(
        "experiments",
        nargs="*",
        choices=sorted(EXPERIMENTS.keys()),
        help="Subset of experiments to run (default: all).",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help=f"Directory for stdout/stderr logs (default: {DEFAULT_LOG_DIR}).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help=f"Dataset root containing labels.csv and visionline/ (default: {DEFAULT_DATA_ROOT}).",
    )
    parser.add_argument(
        "--storage-root",
        type=Path,
        default=None,
        help="Directory for Ray storage/checkpoints (default: <data-root>/storage).",
    )
    parser.add_argument(
        "--auto-mount",
        action="store_true",
        help="Attempt to mount the dataset automatically if it is missing.",
    )
    parser.add_argument(
        "--mount-script",
        type=Path,
        default=DEFAULT_MOUNT_SCRIPT,
        help=f"Mount script to execute when --auto-mount is set (default: {DEFAULT_MOUNT_SCRIPT}).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List registered experiments and exit",
    )
    return parser.parse_args()


def list_experiments() -> None:
    for name in sorted(EXPERIMENTS.keys()):
        print(f"{name:<15} - {EXPERIMENTS[name]['description']}")


def verify_data_root(data_root: Path) -> Tuple[bool, List[str]]:
    missing: List[str] = []
    for desc, rel_path, is_dir in DATA_REQUIREMENTS:
        full_path = data_root / rel_path
        exists = full_path.is_dir() if is_dir else full_path.exists()
        if not exists:
            missing.append(f"{desc} -> {full_path}")
    return (len(missing) == 0, missing)


def run_experiment(name: str, log_dir: Path, data_root: Path, storage_root: Path) -> int:
    entry = EXPERIMENTS[name]
    cmd = list(entry["command"])
    if entry.get("pass_data_root"):
        cmd += ["--data-root", str(data_root)]
    if entry.get("pass_storage_root"):
        cmd += ["--storage-root", str(storage_root)]
    timestamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{timestamp}_{name}.log"
    print(f"[INFO] Running {name}: {' '.join(cmd)}")
    print(f"[INFO] Log -> {log_path}")
    with log_path.open("w") as log_file:
        process = subprocess.Popen(
            cmd,
            cwd=REPO_ROOT,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        return_code = process.wait()
    if return_code == 0:
        print(f"[INFO] {name} finished successfully")
    else:
        print(f"[ERROR] {name} failed with exit code {return_code}")
    return return_code


def main() -> None:
    args = parse_args()
    if args.list:
        list_experiments()
        return

    data_root = args.data_root.expanduser()
    storage_root = (
        args.storage_root.expanduser()
        if args.storage_root
        else (data_root / "storage")
    )
    try:
        storage_root.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        fallback_storage = REPO_ROOT / "local-storage"
        print(
            f"[WARN] Cannot create storage directory at {storage_root} (permission denied). "
            f"Falling back to {fallback_storage}. Use --storage-root to override."
        )
        fallback_storage.mkdir(parents=True, exist_ok=True)
        storage_root = fallback_storage
    storage_root = storage_root.resolve(strict=False)

    data_ready, missing = verify_data_root(data_root)
    if args.auto_mount and not data_ready and data_root == DEFAULT_DATA_ROOT:
        if args.mount_script.exists():
            print(f"[INFO] Attempting auto-mount via {args.mount_script}")
            try:
                subprocess.run(
                    ["bash", str(args.mount_script)],
                    cwd=REPO_ROOT,
                    check=True,
                )
            except subprocess.CalledProcessError as exc:
                print(
                    f"[ERROR] Mount script exited with {exc.returncode}; dataset remains unavailable."
                )
            else:
                data_ready, missing = verify_data_root(data_root)
        else:
            print(f"[ERROR] Mount script not found: {args.mount_script}")
    elif args.auto_mount and data_root != DEFAULT_DATA_ROOT:
        print(
            "[INFO] --auto-mount ignored because a custom --data-root was provided."
        )

    to_run = args.experiments or list(EXPERIMENTS.keys())
    failures: List[Tuple[str, int]] = []
    skipped: List[str] = []
    for name in to_run:
        if EXPERIMENTS[name].get("requires_data", False) and not data_ready:
            print(
                f"[WARN] Skipping {name} (missing dataset artifacts under {data_root})."
            )
            if missing:
                for item in missing:
                    print(f"        - {item}")
            skipped.append(name)
            continue
        code = run_experiment(name, args.log_dir, data_root, storage_root)
        if code != 0:
            failures.append((name, code))
    print("\n[SUMMARY]")
    if skipped:
        print("Skipped (missing dataset): " + ", ".join(skipped))
    if failures:
        print("Failures detected:")
        for name, code in failures:
            print(f"  - {name}: exit code {code}")
        sys.exit(1)
    else:
        if skipped:
            print("Remaining experiments completed successfully.")
        else:
            print("All requested experiments completed successfully")


if __name__ == "__main__":
    main()
