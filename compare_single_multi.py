#!/usr/bin/env python3
"""
Compare single-node vs multi-node training runs using Ray's progress.csv.

Usage examples:

  # Let the script auto-pick the latest run under each base dir:
  python compare_single_multi.py \
      --single results/results-singlenode \
      --multi  results/results-multinode

  # Or explicitly point to specific timestamped dirs:
  python compare_single_multi.py \
      --single results/results-singlenode/20251120-103043 \
      --multi  results/results-multinode/20251120-103941 \
      --outdir results/single-vs-multi
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Dict, Any, Iterable
import json
import re
from datetime import datetime

import pandas as pd
import matplotlib.pyplot as plt


SNAPSHOT_TIME_FMT = "%Y-%m-%d_%H-%M-%S.%f"


def _latest_by_mtime(paths: Iterable[Path]) -> Optional[Path]:
    paths = list(paths)
    if not paths:
        return None
    paths.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return paths[0]


def find_run_dir(base: Path) -> Path:
    """
    Return the directory that owns the newest progress.csv (Tune trial) or,
    if no CSV exists, the newest checkpoint_manager_snapshot.json (plain Train).
    """
    base = base.expanduser().resolve()
    direct = base / "progress.csv"
    if direct.exists():
        return base

    csv_dirs = [csv_path.parent for csv_path in base.rglob("progress.csv")]
    latest_csv_dir = _latest_by_mtime(csv_dirs)
    if latest_csv_dir is not None:
        return latest_csv_dir

    snapshot_dirs = [
        snap.parent for snap in base.rglob("checkpoint_manager_snapshot.json")
    ]
    latest_snapshot_dir = _latest_by_mtime(snapshot_dirs)
    if latest_snapshot_dir is not None:
        return latest_snapshot_dir

    raise FileNotFoundError(
        f"No progress.csv or checkpoint_manager_snapshot.json found under {base}."
    )


def _parse_checkpoint_timestamp(name: str) -> Optional[datetime]:
    prefix = "checkpoint_"
    if not name or not name.startswith(prefix):
        return None
    ts_str = name[len(prefix) :]
    try:
        return datetime.strptime(ts_str, SNAPSHOT_TIME_FMT)
    except ValueError:
        return None


def _load_from_checkpoint_snapshot(run_dir: Path) -> pd.DataFrame:
    snapshot_path = run_dir / "checkpoint_manager_snapshot.json"
    with snapshot_path.open() as fh:
        payload = json.load(fh)
    checkpoint_rows = payload.get("checkpoint_results", [])
    rows = []
    first_ts = None
    prev_ts = None
    trial_id = run_dir.name
    for idx, entry in enumerate(checkpoint_rows):
        metrics = dict(entry.get("metrics", {}))
        if not metrics:
            continue
        checkpoint_name = entry.get("checkpoint_dir_name")
        checkpoint_ts = _parse_checkpoint_timestamp(checkpoint_name)
        if checkpoint_ts and first_ts is None:
            first_ts = checkpoint_ts
        if "epoch" not in metrics:
            metrics["epoch"] = idx
        training_iteration = metrics.get("training_iteration")
        if training_iteration is None:
            epoch_val = metrics.get("epoch")
            training_iteration = int(epoch_val) + 1 if epoch_val is not None else idx + 1
        metrics["training_iteration"] = training_iteration
        metrics["trial_id"] = trial_id
        metrics["checkpoint_dir_name"] = checkpoint_name
        if checkpoint_ts and first_ts:
            metrics["time_total_s"] = (checkpoint_ts - first_ts).total_seconds()
            if prev_ts is None:
                metrics["time_this_iter_s"] = (checkpoint_ts - first_ts).total_seconds()
            else:
                metrics["time_this_iter_s"] = (checkpoint_ts - prev_ts).total_seconds()
            prev_ts = checkpoint_ts
        rows.append(metrics)
    if not rows:
        raise ValueError(f"No metrics found inside {snapshot_path}")
    return pd.DataFrame(rows)


def load_progress(run_dir: Path) -> pd.DataFrame:
    csv_path = run_dir / "progress.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)
    snapshot_path = run_dir / "checkpoint_manager_snapshot.json"
    if snapshot_path.exists():
        return _load_from_checkpoint_snapshot(run_dir)
    raise FileNotFoundError(
        f"Neither progress.csv nor checkpoint_manager_snapshot.json found in {run_dir}"
    )


def choose_x_axis(df: pd.DataFrame) -> str:
    if "training_iteration" in df.columns:
        return "training_iteration"
    if "epoch" in df.columns:
        return "epoch"
    # fallback to row index if nothing else exists
    df["iteration"] = range(len(df))
    return "iteration"


def maybe_get(df: pd.DataFrame, col: str) -> Optional[pd.Series]:
    return df[col] if col in df.columns else None


def last_value(df: pd.DataFrame, col: str):
    if col not in df.columns:
        return None
    series = df[col].dropna()
    if series.empty:
        return None
    return series.iloc[-1]


def last_float(df: pd.DataFrame, col: str) -> Optional[float]:
    value = last_value(df, col)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_params(run_dir: Path) -> Dict[str, Any]:
    params_path = run_dir / "params.json"
    if params_path.exists():
        with params_path.open() as fh:
            return json.load(fh)
    return {}


def extract_lr_from_name(name: str) -> Optional[float]:
    match = re.search(r"lr=([0-9.eE+-]+)", name)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


def load_checkpoint_metrics(run_dir: Path) -> Dict[str, Any]:
    snapshot_candidates = [
        run_dir / "checkpoint_manager_snapshot.json",
        run_dir.parent / "checkpoint_manager_snapshot.json",
    ]
    for snapshot in snapshot_candidates:
        if not snapshot.exists():
            continue
        try:
            with snapshot.open() as fh:
                data = json.load(fh)
            metrics = data.get("latest_checkpoint_result", {}).get("metrics", {})
            if metrics:
                return metrics
        except (json.JSONDecodeError, OSError):
            continue
    return {}


def append_row_to_csv(row: Dict[str, Any], path: Path) -> None:
    df = pd.DataFrame([row])
    header = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, mode="a", index=False, header=header)


def resolve_trial_lr(params: Dict[str, Any], run_dir: Path) -> Optional[float]:
    cfg = params.get("train_loop_config", {})
    lr = cfg.get("lr")
    if lr is None:
        lr = extract_lr_from_name(run_dir.name)
    return lr


def write_single_trial_report(
    df: pd.DataFrame, run_dir: Path, outdir: Path
) -> None:
    trial_id = df["trial_id"].iloc[-1] if "trial_id" in df.columns else run_dir.name
    params = load_params(run_dir)
    cfg = params.get("train_loop_config", {})
    lr = cfg.get("lr")
    if lr is None:
        lr = extract_lr_from_name(run_dir.name)
    if lr is None:
        lr = last_float(df, "lr")
    epochs_configured = cfg.get("epochs")
    epochs_logged = int(df["epoch"].iloc[-1]) + 1 if "epoch" in df.columns else None
    row = {
        "trial": trial_id,
        "lr": lr,
        "num_epochs": epochs_configured or epochs_logged,
        "val_accuracy": float(df["test_accuracy"].iloc[-1]) if "test_accuracy" in df.columns else None,
        "val_loss": float(df["test_loss"].iloc[-1]) if "test_loss" in df.columns else None,
        "train_loss": float(df["train_loss"].iloc[-1]) if "train_loss" in df.columns else None,
        "training_iteration": int(df["training_iteration"].iloc[-1]) if "training_iteration" in df.columns else None,
        "time_since_restore": float(df["time_since_restore"].iloc[-1]) if "time_since_restore" in df.columns else None,
        "num_batches": int(df["iterations_since_restore"].iloc[-1]) if "iterations_since_restore" in df.columns else None,
    }
    per_trial_path = outdir / f"single_trial_{trial_id}.csv"
    pd.DataFrame([row]).to_csv(per_trial_path, index=False)
    append_row_to_csv(row, outdir / "single_trials_total.csv")
    if epochs_configured and row["training_iteration"] and row["training_iteration"] >= epochs_configured:
        print(
            f"[WARN] Single-node trial {trial_id} ran all configured epochs ({epochs_configured}); "
            "Tune stopping did not trigger early."
        )


def write_multi_trial_report(
    df: pd.DataFrame, run_dir: Path, outdir: Path
) -> None:
    trial_id = df["trial_id"].iloc[-1] if "trial_id" in df.columns else run_dir.name
    params = load_params(run_dir)
    cfg = params.get("train_loop_config", {})
    lr = cfg.get("lr")
    if lr is None:
        lr = extract_lr_from_name(run_dir.name)
    if lr is None:
        lr = last_float(df, "lr")
    metrics = load_checkpoint_metrics(run_dir)
    batch_size_metric = metrics.get("batch_size")
    if batch_size_metric is None:
        batch_size_metric = last_float(df, "batch_size") or last_float(df, "batch_size_per_worker")
    row = {
        "trial": trial_id,
        "hostname": df["hostname"].iloc[-1] if "hostname" in df.columns else None,
        "num_workers": metrics.get("num_workers"),
        "epochs_run": (
            int(df["epoch"].iloc[-1]) + 1
            if "epoch" in df.columns
            else (
                int(df["training_iteration"].iloc[-1])
                if "training_iteration" in df.columns
                else None
            )
        ),
        "final_train_loss": float(df["train_loss"].iloc[-1]) if "train_loss" in df.columns else None,
        "time_total_s": float(df["time_total_s"].iloc[-1]) if "time_total_s" in df.columns else None,
        "time_per_iter_s": float(df["time_this_iter_s"].iloc[-1]) if "time_this_iter_s" in df.columns else None,
        "lr": lr,
        "epochs_cfg": cfg.get("epochs"),
        "optimizer": "Adam",
        "batch_size_per_worker": cfg.get("batch_size_per_worker") or batch_size_metric,
        "num_batches": int(df["iterations_since_restore"].iloc[-1]) if "iterations_since_restore" in df.columns else None,
    }
    per_trial_path = outdir / f"multi_trial_{trial_id}.csv"
    pd.DataFrame([row]).to_csv(per_trial_path, index=False)
    append_row_to_csv(row, outdir / "multi_trials_total.csv")
    cfg_epochs = cfg.get("epochs")
    if cfg_epochs and row["epochs_run"] and row["epochs_run"] >= cfg_epochs:
        print(
            f"[WARN] Multi-node trial {trial_id} ran all configured epochs ({cfg_epochs}); "
            "Tune stopping did not trigger early."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare single-node vs multi-node Ray Train runs.")
    parser.add_argument(
        "--single",
        required=True,
        help="Path to single-node results (either run dir with progress.csv or its parent).",
    )
    parser.add_argument(
        "--multi",
        required=True,
        help="Path to multi-node results (either run dir with progress.csv or its parent).",
    )
    parser.add_argument(
        "--outdir",
        default="results/single-vs-multi",
        help="Directory for output plots and summary (default: results/single-vs-multi).",
    )
    args = parser.parse_args()

    single_base = Path(args.single)
    multi_base = Path(args.multi)
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    single_run = find_run_dir(single_base)
    multi_run = find_run_dir(multi_base)

    print("[INFO] Using single-node run dir:", single_run)
    print("[INFO] Using multi-node run dir:", multi_run)

    df_single = load_progress(single_run)
    df_multi = load_progress(multi_run)

    x_col_single = choose_x_axis(df_single)
    x_col_multi = choose_x_axis(df_multi)
    # for simplicity assume same x-axis meaning
    x_col = x_col_single

    # Common helper to save plots
    def savefig(name: str):
        plt.tight_layout()
        plt.savefig(outdir / name)
        plt.close()

    summary_rows = []
    summary_data = {
        "single": {"run_dir": str(single_run)},
        "multi": {"run_dir": str(multi_run)},
        "comparison": {},
    }
    params_single = load_params(single_run)
    params_multi = load_params(multi_run)
    summary_data["single"]["lr"] = resolve_trial_lr(params_single, single_run) or last_float(df_single, "lr")
    summary_data["multi"]["lr"] = resolve_trial_lr(params_multi, multi_run) or last_float(df_multi, "lr")

    # ---- 1) Train loss curve
    s_loss = maybe_get(df_single, "train_loss")
    if s_loss is None:
        s_loss = maybe_get(df_single, "loss")
    m_loss = maybe_get(df_multi, "train_loss")
    if m_loss is None:
        m_loss = maybe_get(df_multi, "loss")

    if s_loss is not None and m_loss is not None:
        plt.figure()
        plt.plot(df_single[x_col], s_loss, label="single-node", marker="o")
        plt.plot(df_multi[x_col], m_loss, label="multi-node", marker="o")
        plt.xlabel(x_col)
        plt.ylabel("train_loss")
        plt.title("Train loss vs " + x_col)
        plt.legend()
        plt.grid(True)
        savefig("loss_compare.png")
        print("[INFO] Wrote loss_compare.png")

    # ---- 2) Accuracy curve (if logged)
    acc_col_candidates = ["test_accuracy", "val_accuracy", "accuracy"]
    acc_single = None
    acc_multi = None
    for c in acc_col_candidates:
        if c in df_single.columns and c in df_multi.columns:
            acc_single = df_single[c]
            acc_multi = df_multi[c]
            acc_col = c
            break
    else:
        acc_col = None

    if acc_col is not None:
        plt.figure()
        plt.plot(df_single[x_col], acc_single, label="single-node", marker="o")
        plt.plot(df_multi[x_col], acc_multi, label="multi-node", marker="o")
        plt.xlabel(x_col)
        plt.ylabel(acc_col)
        plt.title(f"{acc_col} vs {x_col}")
        plt.legend()
        plt.grid(True)
        savefig("accuracy_compare.png")
        print("[INFO] Wrote accuracy_compare.png")
        # LR vs accuracy scatter
        lrs = [
            summary_data["single"].get("lr"),
            summary_data["multi"].get("lr"),
        ]
        if all(l is not None for l in lrs):
            accs = [float(acc_single.iloc[-1]), float(acc_multi.iloc[-1])]
            labels = ["single-node", "multi-node"]
            plt.figure()
            plt.scatter(lrs, accs, c=["blue", "orange"])
            for i, label in enumerate(labels):
                plt.annotate(label, (lrs[i], accs[i]))
            plt.xlabel("learning_rate")
            plt.ylabel(acc_col)
            plt.title("Learning rate vs accuracy")
            plt.grid(True)
            savefig("lr_vs_accuracy.png")
            print("[INFO] Wrote lr_vs_accuracy.png")

    # ---- 3) Runtime comparison (total time)
    time_col_candidates = ["time_total_s", "time_since_start_s", "time_total"]
    time_single = None
    time_multi = None
    for c in time_col_candidates:
        if c in df_single.columns and c in df_multi.columns:
            time_single = df_single[c].iloc[-1]
            time_multi = df_multi[c].iloc[-1]
            time_col = c
            break
    else:
        time_col = None

    if time_col is not None and time_multi is not None and time_multi > 0:
        plt.figure()
        plt.bar(["single-node", "multi-node"], [time_single, time_multi])
        plt.ylabel("total time (s)")
        plt.title(f"Total training time ({time_col})")
        savefig("runtime_compare.png")
        print("[INFO] Wrote runtime_compare.png")

        speedup = time_single / time_multi
        plt.figure()
        plt.bar(["speedup"], [speedup])
        plt.ylabel("speedup (single_time / multi_time)")
        plt.title("Scaling speedup")
        savefig("speedup.png")
        print("[INFO] Wrote speedup.png")

        summary_rows.append(
            {
                "metric": "total_time_s",
                "column": time_col,
                "single": time_single,
                "multi": time_multi,
                "speedup_single_over_multi": speedup,
            }
        )
        summary_data["single"]["duration_seconds"] = float(time_single)
        summary_data["multi"]["duration_seconds"] = float(time_multi)
        summary_data["comparison"]["speedup_single_over_multi"] = float(speedup)

    if "time_this_iter_s" in df_single.columns and "time_this_iter_s" in df_multi.columns:
        plt.figure()
        plt.plot(df_single[x_col], df_single["time_this_iter_s"], label="single-node", marker="o")
        plt.plot(df_multi[x_col], df_multi["time_this_iter_s"], label="multi-node", marker="o")
        plt.xlabel(x_col)
        plt.ylabel("time_this_iter_s")
        plt.title("Iteration time per step")
        plt.legend()
        plt.grid(True)
        savefig("time_per_iteration.png")
        print("[INFO] Wrote time_per_iteration.png")

    # ---- 4) Batch size comparison
    batch_col_candidates = [
        "batch_size",
        "batch_size_per_worker",
        "train_loop_config/batch_size",
        "train_loop_config/batch_size_per_worker",
    ]

    batch_single = None
    batch_multi = None
    batch_col = None
    for c in batch_col_candidates:
        if c in df_single.columns and c in df_multi.columns:
            val_single = df_single[c].dropna()
            val_multi = df_multi[c].dropna()
            if not val_single.empty and not val_multi.empty:
                batch_single = float(val_single.iloc[-1])
                batch_multi = float(val_multi.iloc[-1])
                batch_col = c
                break

    if batch_col is not None:
        plt.figure()
        plt.bar(["single-node", "multi-node"], [batch_single, batch_multi])
        plt.ylabel(batch_col)
        plt.title("Batch size comparison")
        savefig("batch_size_compare.png")
        print("[INFO] Wrote batch_size_compare.png")

        summary_rows.append(
            {
                "metric": "batch_size",
                "column": batch_col,
                "single": batch_single,
                "multi": batch_multi,
            }
        )
        summary_data["single"]["batch_size"] = batch_single
        summary_data["multi"]["batch_size"] = batch_multi

    # ---- 5) Final loss / accuracy summary
    if s_loss is not None and m_loss is not None:
        summary_rows.append(
            {
                "metric": "final_train_loss",
                "column": s_loss.name,
                "single": float(s_loss.iloc[-1]),
                "multi": float(m_loss.iloc[-1]),
            }
        )
        summary_data["single"]["final_train_loss"] = float(s_loss.iloc[-1])
        summary_data["multi"]["final_train_loss"] = float(m_loss.iloc[-1])

    if acc_col is not None:
        summary_rows.append(
            {
                "metric": "final_accuracy_like",
                "column": acc_col,
                "single": float(acc_single.iloc[-1]),
                "multi": float(acc_multi.iloc[-1]),
            }
        )
        summary_data["single"][acc_col] = float(acc_single.iloc[-1])
        summary_data["multi"][acc_col] = float(acc_multi.iloc[-1])

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_path = outdir / "summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print("[INFO] Wrote", summary_path)

    if "training_iteration" in df_single.columns and "training_iteration" in df_multi.columns:
        single_iters = int(df_single["training_iteration"].iloc[-1])
        multi_iters = int(df_multi["training_iteration"].iloc[-1])
        plt.figure()
        plt.bar(["single-node", "multi-node"], [single_iters, multi_iters])
        plt.ylabel("training_iteration count")
        plt.title("Iterations completed per trial")
        savefig("training_iteration_compare.png")
        print("[INFO] Wrote training_iteration_compare.png")
        summary_data["single"]["training_iterations"] = single_iters
        summary_data["multi"]["training_iterations"] = multi_iters

    summary_json_path = outdir / "summary.json"
    with summary_json_path.open("w", encoding="utf-8") as fp:
        json.dump(summary_data, fp, indent=2)
    print("[INFO] Wrote", summary_json_path)

    write_single_trial_report(df_single, single_run, outdir)
    write_multi_trial_report(df_multi, multi_run, outdir)

    print("[INFO] Comparison complete. Outputs in:", outdir)


if __name__ == "__main__":
    main()
