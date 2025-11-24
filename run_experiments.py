#!/usr/bin/env python3

import argparse
import subprocess
import sys
from pathlib import Path
import datetime as dt
import os

# Paths relative to this file and its parent workspace
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[0]

TRAIN_SCRIPT_DEFAULT = SCRIPT_DIR / "ray-train-data" / "ray-data-train.py"
TRAIN_SCRIPT_OPT = SCRIPT_DIR / "ray-train-data" / "ray-data-train-optimized-overhead.py"
TUNE_SCRIPT_DEFAULT = SCRIPT_DIR / "ray-data-train-tune" / "ray-data-train-tune.py"
TUNE_SCRIPT_OPT = SCRIPT_DIR / "ray-data-train-tune" / "ray-data-train-tune-optimized-overhead.py"
COMPARE_SCRIPT = SCRIPT_DIR / "compare_single_multi.py"

DEFAULT_DATA_ROOT = Path("/srv/nfs/kube-ray")
DEFAULT_SHARED_STORAGE_ROOT = DEFAULT_DATA_ROOT / "storage"

os.umask(0o002)


def run_cmd(cmd, cwd):
    print("[RUN]", " ".join(str(c) for c in cmd))
    proc = subprocess.Popen(cmd, cwd=str(cwd))
    return proc.wait()


def ensure_dir_with_mode(path: Path, mode: int = 0o777):
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, mode)
    except PermissionError:
        pass


def ensure_dirs(base: Path):
    """Ensure the shared storage tree exists."""
    ensure_dir_with_mode(base)
    ensure_dir_with_mode(base / "results-singlenode")
    ensure_dir_with_mode(base / "results-multinode")
    ensure_dir_with_mode(base / "tuning")


def run_single_node(train_script: Path, data_root: str, storage_root: str, workers: int):
    cmd = [
        sys.executable,
        str(train_script),
        "--data-root", data_root,
        "--storage-root", storage_root,
        "--num-workers", str(workers),
        "--use-gpu"
    ]
    code = run_cmd(cmd, REPO_ROOT)
    if code != 0:
        raise RuntimeError("Single-node training failed")
    return storage_root


def run_multi_node(train_script: Path, data_root: str, storage_root: str, workers: int):
    cmd = [
        sys.executable,
        str(train_script),
        "--data-root", data_root,
        "--storage-root", storage_root,
        "--num-workers", str(workers),
        "--use-gpu" 
    ]
    code = run_cmd(cmd, REPO_ROOT)
    if code != 0:
        raise RuntimeError("Multi-node training failed")
    return storage_root


def run_tuning(tune_script: Path, data_root: str, storage_root: str):
    cmd = [
        sys.executable,
        str(tune_script),
        "--data-root", data_root,
        "--storage-root", storage_root
    ]
    code = run_cmd(cmd, REPO_ROOT)
    if code != 0:
        raise RuntimeError("Tuning failed")
    return storage_root


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument(
        "--shared-storage-root",
        default=None,
        help="Shared filesystem or cloud URI accessible by the whole cluster"
             " (default: <data-root>/storage).",
    )
    parser.add_argument(
        "--optimized-overhead",
        action="store_true",
        help="Use optimized Ray train/tune scripts to reduce cluster overhead.",
    )
    parser.add_argument(
        "--auto-compare",
        action="store_true",
        help="Run compare_single_multi.py after successful single/multi runs.",
    )
    parser.add_argument(
        "--compare-outdir",
        default=None,
        help="Override output directory for comparison reports when --auto-compare is used "
             "(default: <shared-storage-root>/single-vs-multi/<timestamp>).",
    )
    parser.add_argument("--with-tuning", action="store_true")
    parser.add_argument("--single-workers", type=int, default=1)
    parser.add_argument("--multi-workers", type=int, default=2)
    args = parser.parse_args()

    data_root = Path(args.data_root).expanduser().resolve(strict=False)
    raw_shared_root = args.shared_storage_root or str(DEFAULT_SHARED_STORAGE_ROOT)
    shared_storage_root = Path(raw_shared_root).expanduser().resolve(strict=False)
    ensure_dirs(shared_storage_root)

    train_script = TRAIN_SCRIPT_OPT if args.optimized_overhead else TRAIN_SCRIPT_DEFAULT
    tune_script = TUNE_SCRIPT_OPT if args.optimized_overhead else TUNE_SCRIPT_DEFAULT

    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")

    single_out = shared_storage_root / "results-singlenode" / ts
    multi_out = shared_storage_root / "results-multinode" / ts
    tuning_out = shared_storage_root / "tuning" / ts
    for path in (single_out, multi_out, tuning_out):
        ensure_dir_with_mode(path)

    print("\n=== Running Single-Node Training ===")
    data_root_str = str(data_root)
    single_path = run_single_node(
        train_script, data_root_str, str(single_out), args.single_workers
    )

    print("\n=== Running Multi-Node Training ===")
    multi_path = run_multi_node(
        train_script, data_root_str, str(multi_out), args.multi_workers
    )

    tuning_path = None
    if args.with_tuning:
        print("\n=== Running Tuning ===")
        tuning_path = run_tuning(tune_script, data_root_str, str(tuning_out))

    if args.auto_compare:
        if args.compare_outdir:
            compare_outdir = Path(args.compare_outdir).expanduser()
        else:
            compare_outdir = Path(shared_storage_root) / "single-vs-multi" / ts
        compare_cmd = [
            sys.executable,
            str(COMPARE_SCRIPT),
            "--single", single_path,
            "--multi", multi_path,
            "--outdir", str(compare_outdir),
        ]
        print("\n=== Generating Comparison Report ===")
        compare_code = run_cmd(compare_cmd, SCRIPT_DIR)
        if compare_code != 0:
            print("[WARN] Comparison script failed; see logs above.")

    print("\n=== DONE ===")
    print("Single-node results:", single_path)
    print("Multi-node results:", multi_path)
    if args.with_tuning:
        print("Tuning results:", tuning_path)


if __name__ == "__main__":
    main()
