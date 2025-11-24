from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

DEFAULT_DATA_ROOT = Path("/srv/nfs/kube-ray")


@dataclass
class DatasetPaths:
    data_root: Path
    storage_root: Union[Path, str]
    checkpoint_dir: Optional[Path] = None
    keep_dir: Optional[Path] = None


def add_dataset_args(
    parser: argparse.ArgumentParser,
    *,
    include_checkpoint: bool = False,
    include_keep_dir: bool = False,
) -> argparse.ArgumentParser:
    """Attach common dataset/storage arguments to a parser."""
    parser.add_argument(
        "--data-root",
        default=os.environ.get("RAY_DATA_ROOT", str(DEFAULT_DATA_ROOT)),
        help="Directory containing labels.csv and visionline/.",
    )
    parser.add_argument(
        "--storage-root",
        default=os.environ.get("RAY_STORAGE_ROOT"),
        help="Directory for Ray storage/checkpoints (default: <data-root>/storage).",
    )
    if include_checkpoint:
        parser.add_argument(
            "--checkpoint-dir",
            default=os.environ.get("RAY_CHECKPOINT_EXPORT"),
            help="Directory to export the best checkpoint (default: <storage-root>/best-checkpoints).",
        )
    if include_keep_dir:
        parser.add_argument(
            "--keep-dir",
            default=os.environ.get("RAY_CHECKPOINT_KEEP", "checkpoints"),
            help="Subdirectory inside storage root to preserve during cleanup.",
        )
    parser.set_defaults(
        _include_checkpoint=include_checkpoint, _include_keep_dir=include_keep_dir
    )
    return parser


def resolve_dataset_paths(args: argparse.Namespace) -> DatasetPaths:
    include_checkpoint = getattr(args, "_include_checkpoint", False)
    include_keep_dir = getattr(args, "_include_keep_dir", False)

    data_root = Path(args.data_root).expanduser().resolve(strict=False)

    raw_storage = args.storage_root
    storage_root = (
        Path(raw_storage).expanduser()
        if raw_storage
        else data_root / "storage"
    )
    storage_root.mkdir(parents=True, exist_ok=True)
    storage_root = storage_root.resolve(strict=False)

    checkpoint_dir = None
    if include_checkpoint:
        raw_checkpoint = getattr(args, "checkpoint_dir", None)
        checkpoint_dir = (
            Path(raw_checkpoint).expanduser()
            if raw_checkpoint
            else storage_root / "best-checkpoints"
        )
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_dir = checkpoint_dir.resolve(strict=False)

    keep_dir = None
    if include_keep_dir:
        keep_name = getattr(args, "keep_dir", "checkpoints")
        keep_dir = storage_root / keep_name
        keep_dir.mkdir(parents=True, exist_ok=True)
        keep_dir = keep_dir.resolve(strict=False)

    return DatasetPaths(
        data_root=data_root,
        storage_root=storage_root,
        checkpoint_dir=checkpoint_dir,
        keep_dir=keep_dir,
    )
