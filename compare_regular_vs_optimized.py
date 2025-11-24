#!/usr/bin/env python3
"""Compare regular vs optimized Ray runs for both single-node and multi-node states.

Usage example:

  python compare_regular_vs_optimized.py \
      --regular /srv/nfs/kube-ray/storage/results-singlenode/20251123-125454/storage \
      --optimized /srv/nfs/kube-ray/storage/results-singlenode/20251124-101010/storage \
      --outdir /srv/nfs/kube-ray/storage/regular-vs-optimized/20251124-compare

The script expects *each* of the two paths to point somewhere inside a run directory that
includes ``results-singlenode/<timestamp>/`` or ``results-multinode/<timestamp>/``. The
timestamp is used to locate the matching single-node and multi-node runs produced by the
same ``run_experiments.py`` invocation (regular vs optimized), after which metrics are
loaded and plotted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd

STATE_TOKENS = {
    "single": "results-singlenode",
    "multi": "results-multinode",
}
STATE_TITLES = {"single": "Single Node", "multi": "Multi Node"}
SNAPSHOT_TIME_FMT = "%Y-%m-%d_%H-%M-%S.%f"


def _latest_by_mtime(paths: Iterable[Path]) -> Optional[Path]:
    paths = [p for p in paths if p.exists()]
    if not paths:
        return None
    paths.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return paths[0]


def find_run_dir(base: Path) -> Path:
    base = base.expanduser().resolve()
    direct = base / "progress.csv"
    if direct.exists():
        return base

    csv_dirs = [csv_path.parent for csv_path in base.rglob("progress.csv")]
    latest_csv_dir = _latest_by_mtime(csv_dirs)
    if latest_csv_dir is not None:
        return latest_csv_dir

    snapshot_dirs = [snap.parent for snap in base.rglob("checkpoint_manager_snapshot.json")]
    latest_snapshot_dir = _latest_by_mtime(snapshot_dirs)
    if latest_snapshot_dir is not None:
        return latest_snapshot_dir

    raise FileNotFoundError(
        f"No progress.csv or checkpoint_manager_snapshot.json found under {base}."
    )


def _parse_checkpoint_timestamp(name: str):
    from datetime import datetime

    prefix = "checkpoint_"
    if not name or not name.startswith(prefix):
        return None
    ts_str = name[len(prefix):]
    try:
        return datetime.strptime(ts_str, SNAPSHOT_TIME_FMT)
    except ValueError:
        return None


def _load_from_checkpoint_snapshot(run_dir: Path) -> pd.DataFrame:
    snapshot_path = run_dir / "checkpoint_manager_snapshot.json"
    with snapshot_path.open() as fh:
        payload = json.load(fh)
    rows = []
    checkpoint_entries = payload.get("checkpoint_results", [])
    first_ts = None
    prev_ts = None
    trial_id = run_dir.name
    for idx, entry in enumerate(checkpoint_entries):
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
        epoch_val = metrics.get("epoch")
        if training_iteration is None:
            training_iteration = int(epoch_val) + 1 if epoch_val is not None else idx + 1
        metrics["training_iteration"] = training_iteration
        metrics["trial_id"] = trial_id
        metrics["checkpoint_dir_name"] = checkpoint_name
        if checkpoint_ts and first_ts:
            metrics["time_total_s"] = (checkpoint_ts - first_ts).total_seconds()
            metrics["time_this_iter_s"] = (
                (checkpoint_ts - first_ts).total_seconds()
                if prev_ts is None
                else (checkpoint_ts - prev_ts).total_seconds()
            )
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


def maybe_get(df: pd.DataFrame, col: str) -> Optional[pd.Series]:
    return df[col] if col in df.columns else None


def pick_series(*series_candidates: Optional[pd.Series]) -> Optional[pd.Series]:
    for series in series_candidates:
        if series is not None:
            return series
    return None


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


def to_python_scalar(value):
    if value is None:
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def align_x_axis(df_a: pd.DataFrame, df_b: pd.DataFrame) -> str:
    for candidate in ("training_iteration", "epoch"):
        if candidate in df_a.columns and candidate in df_b.columns:
            return candidate
    if "iteration" not in df_a.columns:
        df_a["iteration"] = range(len(df_a))
    if "iteration" not in df_b.columns:
        df_b["iteration"] = range(len(df_b))
    return "iteration"


def locate_run_family(path_arg: Path) -> Tuple[str, Dict[str, Path]]:
    """Return (timestamp, {state: run_dir}) inferred from any path inside the run."""

    path = path_arg.expanduser().resolve()
    current = path
    child = None
    while True:
        if current.name in STATE_TOKENS.values():
            if child is None:
                raise ValueError(
                    f"Provided path {path} must include a timestamp below {current.name}."
                )
            timestamp_dir = child
            timestamp = timestamp_dir.name
            root = current.parent
            runs = {}
            for state, token in STATE_TOKENS.items():
                state_parent = root / token / timestamp
                if not state_parent.exists():
                    raise FileNotFoundError(
                        f"Unable to locate {token}/{timestamp} under {root}."
                    )
                runs[state] = find_run_dir(state_parent)
            return timestamp, runs
        if current.parent == current:
            break
        child = current
        current = current.parent
    raise ValueError(
        f"Could not infer run family from {path}. Ensure the path sits under results-singlenode/ or results-multinode/."
    )


def plot_curve(
    state: str,
    metric: str,
    ylabel: str,
    df_regular: pd.DataFrame,
    df_optimized: pd.DataFrame,
    series_regular: pd.Series,
    series_optimized: pd.Series,
    x_col: str,
    outdir: Path,
) -> None:
    plt.figure()
    plt.plot(df_regular[x_col], series_regular, label="regular", marker="o")
    plt.plot(df_optimized[x_col], series_optimized, label="optimized", marker="o")
    plt.xlabel(x_col)
    plt.ylabel(ylabel)
    plt.title(f"{STATE_TITLES[state]}: {ylabel}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(outdir / f"{state}_{metric}.png")
    plt.close()


def plot_runtime_bars(state: str, regular_time: float, optimized_time: float, outdir: Path) -> None:
    plt.figure()
    plt.bar(["regular", "optimized"], [regular_time, optimized_time])
    plt.ylabel("total time (s)")
    plt.title(f"{STATE_TITLES[state]}: Total Training Time")
    plt.tight_layout()
    plt.savefig(outdir / f"{state}_runtime.png")
    plt.close()


def summarize_df(df: pd.DataFrame) -> Dict[str, Optional[float]]:
    summary = {
        "final_train_loss": last_float(df, "train_loss") or last_float(df, "loss"),
        "final_test_loss": last_float(df, "test_loss"),
        "final_accuracy": last_float(df, "test_accuracy")
        or last_float(df, "val_accuracy")
        or last_float(df, "accuracy"),
        "duration_seconds": last_float(df, "time_total_s")
        or last_float(df, "time_total")
        or last_float(df, "time_since_restore"),
        "time_per_iter_s": last_float(df, "time_this_iter_s"),
        "training_iterations": last_value(df, "training_iteration"),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare regular vs optimized Ray runs for both single-node and multi-node states."
        )
    )
    parser.add_argument(
        "--regular",
        required=True,
        help=(
            "Path inside the regular run tree (must include results-singlenode/<ts> or results-multinode/<ts>)."
        ),
    )
    parser.add_argument(
        "--optimized",
        required=True,
        help=(
            "Path inside the optimized run tree (must include results-singlenode/<ts> or results-multinode/<ts>)."
        ),
    )
    parser.add_argument(
        "--outdir",
        default="results/regular-vs-optimized",
        help="Directory for output plots and summary (default: results/regular-vs-optimized)",
    )
    args = parser.parse_args()

    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    regular_timestamp, regular_runs = locate_run_family(Path(args.regular))
    optimized_timestamp, optimized_runs = locate_run_family(Path(args.optimized))

    summary_rows = []
    summary = {
        "regular": {"timestamp": regular_timestamp},
        "optimized": {"timestamp": optimized_timestamp},
        "states": {},
    }

    for state in ("single", "multi"):
        regular_dir = regular_runs[state]
        optimized_dir = optimized_runs[state]
        df_regular = load_progress(regular_dir)
        df_optimized = load_progress(optimized_dir)
        x_col = align_x_axis(df_regular, df_optimized)

        metrics_regular = summarize_df(df_regular)
        metrics_optimized = summarize_df(df_optimized)
        comparison = {}
        if (
            metrics_regular.get("duration_seconds")
            and metrics_optimized.get("duration_seconds")
            and metrics_optimized["duration_seconds"] > 0
        ):
            comparison["speedup_regular_over_optimized"] = (
                metrics_regular["duration_seconds"] / metrics_optimized["duration_seconds"]
            )
        if metrics_regular.get("final_accuracy") is not None and metrics_optimized.get("final_accuracy") is not None:
            comparison["accuracy_delta"] = (
                metrics_optimized["final_accuracy"] - metrics_regular["final_accuracy"]
            )

        summary["states"][state] = {
            "regular": {
                "dir": str(regular_dir),
                **{k: to_python_scalar(v) for k, v in metrics_regular.items()},
            },
            "optimized": {
                "dir": str(optimized_dir),
                **{k: to_python_scalar(v) for k, v in metrics_optimized.items()},
            },
            "comparison": {k: to_python_scalar(v) for k, v in comparison.items()},
        }

        # Train loss curve
        reg_loss = pick_series(maybe_get(df_regular, "train_loss"), maybe_get(df_regular, "loss"))
        opt_loss = pick_series(maybe_get(df_optimized, "train_loss"), maybe_get(df_optimized, "loss"))
        if reg_loss is not None and opt_loss is not None:
            plot_curve(
                state,
                "train_loss",
                "train_loss",
                df_regular,
                df_optimized,
                reg_loss,
                opt_loss,
                x_col,
                outdir,
            )

        # Accuracy curve
        for candidate in ("test_accuracy", "val_accuracy", "accuracy"):
            reg_acc = maybe_get(df_regular, candidate)
            opt_acc = maybe_get(df_optimized, candidate)
            if reg_acc is not None and opt_acc is not None:
                plot_curve(
                    state,
                    f"{candidate}",
                    candidate,
                    df_regular,
                    df_optimized,
                    reg_acc,
                    opt_acc,
                    x_col,
                    outdir,
                )
                break

        # Runtime comparison
        rt_regular = metrics_regular.get("duration_seconds")
        rt_optimized = metrics_optimized.get("duration_seconds")
        if rt_regular is not None and rt_optimized is not None:
            plot_runtime_bars(state, rt_regular, rt_optimized, outdir)

        # Iteration time curves
        reg_iter_time = maybe_get(df_regular, "time_this_iter_s")
        opt_iter_time = maybe_get(df_optimized, "time_this_iter_s")
        if reg_iter_time is not None and opt_iter_time is not None:
            plot_curve(
                state,
                "time_per_iter",
                "time_this_iter_s",
                df_regular,
                df_optimized,
                reg_iter_time,
                opt_iter_time,
                x_col,
                outdir,
            )

        # Summary rows for CSV
        for metric_key, metric_label in (
            ("final_train_loss", "final_train_loss"),
            ("final_test_loss", "final_test_loss"),
            ("final_accuracy", "final_accuracy"),
            ("duration_seconds", "duration_seconds"),
        ):
            summary_rows.append(
                {
                    "state": state,
                    "metric": metric_label,
                    "regular": to_python_scalar(metrics_regular.get(metric_key)),
                    "optimized": to_python_scalar(metrics_optimized.get(metric_key)),
                }
            )

    summary_json = outdir / "summary.json"
    with summary_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(outdir / "summary.csv", index=False)

    print("[INFO] Comparison complete.")
    print("[INFO] Regular run timestamp:", regular_timestamp)
    print("[INFO] Optimized run timestamp:", optimized_timestamp)
    print("[INFO] Outputs in:", outdir)


if __name__ == "__main__":
    main()
