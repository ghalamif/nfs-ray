import argparse
import os
os.environ.setdefault("RAY_TRAIN_V2_ENABLED", "0")
os.environ.setdefault("RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION", "0.7")

import subprocess
import sys
from pathlib import Path
import tempfile
import shutil

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from torch.nn import CrossEntropyLoss, Linear
from torch.optim import Adam
from torch.amp import GradScaler
import pandas as pd
import numpy as np

from torchvision import transforms
from torchvision.models import resnet18

from typing import Any, Dict, Optional

import ray
from ray import train, tune
from ray.data import DataContext
from ray.train import ScalingConfig
from ray.train.torch import TorchTrainer
from ray.train import FailureConfig
from ray.tune.schedulers import ASHAScheduler
from ray.tune import Tuner, TuneConfig, RunConfig

from utils.dataset_cli import add_dataset_args, resolve_dataset_paths


parser = argparse.ArgumentParser(description="Ray Data + Tune pipeline")
add_dataset_args(parser, include_keep_dir=True)
parser.add_argument(
    "--num-workers",
    type=int,
    default=int(os.environ.get("RAY_NUM_WORKERS", 1)),
)
parser.add_argument(
    "--use-gpu",
    action=argparse.BooleanOptionalAction,
    default=None,
)
args = parser.parse_args()

paths = resolve_dataset_paths(args)
DATA_ROOT = paths.data_root
STORAGE_ROOT = paths.storage_root
KEEP_DIRECTORY = paths.keep_dir
DATA_ROOT.mkdir(parents=True, exist_ok=True)


def _env_bool(name: str):
    value = os.environ.get(name)
    if value is None:
        return None
    if value.lower() in {"1", "true", "yes", "on"}:
        return True
    if value.lower() in {"0", "false", "no", "off"}:
        return False
    return None


def ensure_ray_connection():
    if ray.is_initialized():
        return
    ray_address = os.environ.get("RAY_ADDRESS", "auto")
    try:
        ray.init(address=ray_address, ignore_reinit_error=True)
    except Exception:
        ray.init(ignore_reinit_error=True)


def get_visible_gpu_count() -> int:
    ensure_ray_connection()
    try:
        resources = ray.cluster_resources()
    except Exception:
        resources = None
    if resources:
        gpu_total = resources.get("GPU", 0)
        try:
            return int(gpu_total)
        except Exception:
            return int(float(gpu_total))
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def _detect_primary_interface() -> Optional[str]:
    try:
        route = subprocess.check_output(
            ["ip", "route", "get", "8.8.8.8"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return None
    tokens = route.split()
    if "dev" in tokens:
        idx = tokens.index("dev")
        if idx + 1 < len(tokens):
            return tokens[idx + 1]
    return None


def ensure_nccl_socket_ifname():
    if os.environ.get("NCCL_SOCKET_IFNAME"):
        return
    iface = _detect_primary_interface()
    if iface:
        os.environ["NCCL_SOCKET_IFNAME"] = iface


for item in STORAGE_ROOT.iterdir():
    if item == KEEP_DIRECTORY:
        continue
    if item.is_file() or item.is_symlink():
        item.unlink()
    elif item.is_dir():
        shutil.rmtree(item)

LABELS_CSV = DATA_ROOT / "labels.csv"
VISIONLINE_DIR = DATA_ROOT / "visionline"

context = DataContext.get_current()
context.verbose_stats_logs = True
ray.data.DataContext.get_current().DEFAULT_ENABLE_PROGRESS_BAR_NAME_TRUNCATION = False

ensure_ray_connection()


def parse_filename(row: Dict[str, Any]) -> Dict[str, Any]:
    row["filename"] = os.path.basename(row["path"])
    return row


def transform_image(row: Dict[str, Any]) -> Dict[str, Any]:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.Resize((128, 128)),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    row["image"] = transform(row["image"])
    return row


labels_df = pd.read_csv(LABELS_CSV)
labels_dict = pd.Series(labels_df["Class"].values, index=labels_df["Part ID"]).to_dict()


def add_label(row: Dict[str, Any]) -> Dict[str, Any]:
    part_id = row["filename"]
    row["label"] = 1 if labels_dict.get(part_id) == "OK" else 0
    return row


def convert_to_torch(row: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    row["tensor"] = torch.tensor(row["image"], dtype=torch.float32)
    row["label"] = torch.tensor(row["label"], dtype=torch.long)
    return row


def filter_numerical_columns(row: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    return {key: row[key] for key in ["tensor", "label"]}


processed_image_ds = (
    ray.data.read_images(str(VISIONLINE_DIR), mode="RGB", include_paths=True)
        .map(transform_image)
        .map(parse_filename)
        .map(add_label)
        .map(convert_to_torch)
        .map(filter_numerical_columns)
)


def train_func(config: Dict):
    ensure_nccl_socket_ifname()

    lr = config["lr"]
    epochs = config["epochs"]
    batch_size = config["batch_size_per_worker"]

    model = resnet18(num_classes=2)
    num_ftrs = model.fc.in_features
    model.fc = Linear(num_ftrs, 2)
    model = ray.train.torch.prepare_model(model)

    criterion = CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=config["weight_decay"])
    scaler = GradScaler(enabled=torch.cuda.is_available())

    train_data_shard = train.get_dataset_shard("train")
    test_data_shard = train.get_dataset_shard("test")

    train_dl = train_data_shard.iter_torch_batches(
        batch_size=batch_size, dtypes=torch.float32
    )
    test_dl = test_data_shard.iter_torch_batches(
        batch_size=batch_size, dtypes=torch.float32
    )

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        batch_count = 0

        for batch in train_dl:
            images, labels = batch["tensor"].float(), batch["label"].long()
            optimizer.zero_grad()

            if torch.cuda.is_available():
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            batch_count += 1

        avg_loss = running_loss / batch_count if batch_count > 0 else float("inf")

        model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        test_batches = 0

        with torch.no_grad():
            for batch in test_dl:
                images, labels = batch["tensor"].float(), batch["label"].long()
                outputs = model(images)
                loss = criterion(outputs, labels)
                total_loss += loss.item()

                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                test_batches += 1

        test_loss = total_loss / test_batches if test_batches > 0 else float("inf")
        accuracy = correct / total if total > 0 else 0.0

        metrics = {
            "train_loss": avg_loss,
            "epoch": epoch,
            "test_loss": test_loss,
            "test_accuracy": accuracy,
        }

        with tempfile.TemporaryDirectory() as temp_checkpoint_dir:
            state_dict = (
                model.module.state_dict()
                if hasattr(model, "module")
                else model.state_dict()
            )
            torch.save(
                state_dict,
                os.path.join(temp_checkpoint_dir, "model.pt"),
            )
            train.report(
                metrics=metrics,
                checkpoint=train.Checkpoint.from_directory(temp_checkpoint_dir),
            )


train_dataset, test_dataset = processed_image_ds.train_test_split(
    test_size=0.25, shuffle=True
)

total_batch_size = 256
num_workers = max(1, args.num_workers)
env_gpu = _env_bool("RAY_USE_GPU")

if args.use_gpu is not None:
    use_gpu = args.use_gpu
elif env_gpu is not None:
    use_gpu = env_gpu
else:
    use_gpu = torch.cuda.is_available()

available_gpus = get_visible_gpu_count() if use_gpu else 0
if use_gpu and available_gpus == 0:
    use_gpu = False
elif use_gpu and num_workers > available_gpus:
    num_workers = max(1, available_gpus)

batch_size_per_worker = max(1, total_batch_size // num_workers)


trainer = TorchTrainer(
    train_func,
    datasets={"train": train_dataset, "test": test_dataset},
    scaling_config=ScalingConfig(
        num_workers=num_workers,
        use_gpu=use_gpu,
    ),
    run_config=RunConfig(
        storage_path=str(STORAGE_ROOT),
        name="storage",
    ),
)

scheduler = ASHAScheduler(
    metric="test_loss",
    mode="min",
    max_t=20,
    grace_period=5,
    reduction_factor=3,
)

tuner = Tuner(
    trainer,
    param_space={
        "train_loop_config": {
            "lr": tune.loguniform(1e-6, 1e-1),
            "batch_size_per_worker": tune.grid_search([8, 16, 32, 64]),
            "epochs": 12,
            "weight_decay": tune.loguniform(1e-6, 1e-3),
            }
        },
    
    tune_config=TuneConfig(
        scheduler=scheduler,
        num_samples=30,
    ),
)

results = tuner.fit()
ray.shutdown()
