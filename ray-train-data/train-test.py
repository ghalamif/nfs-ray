import argparse
import os
os.environ.setdefault("RAY_TRAIN_V2_ENABLED", "0")
import sys
from pathlib import Path
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from torch.nn import CrossEntropyLoss, Linear
from torch.optim import Adam, SGD
from typing import Any, Dict, Optional
from torch.cuda.amp import GradScaler
#import numpy as np
from torchvision import transforms
#from PIL import Image
import pandas as pd
import ray
from ray import train, tune, data, air
from ray.tune import Tuner, TuneConfig, RunConfig
from ray.train import ScalingConfig
from ray.train.torch import TorchTrainer
from ray.data import DataContext
import ray.train.torch
from torchvision.models import resnet18
from ray.train import FailureConfig

from ray.train import Checkpoint
from ray.air.config import CheckpointConfig
from utils.dataset_cli import add_dataset_args, resolve_dataset_paths

#from ray.train.torch import TorchPredictor
#from ray.train.batch_predictor import BatchPredictor



#import logging
import tempfile
#logging.basicConfig(level=logging.DEBUG)


parser = argparse.ArgumentParser(description="Ray Train + Tune workflow")
add_dataset_args(parser, include_checkpoint=True)
parser.add_argument(
    "--num-workers",
    type=int,
    default=int(os.environ.get("RAY_NUM_WORKERS", 1)),
    help="Number of Ray Train workers (default: 1 or RAY_NUM_WORKERS).",
)
parser.add_argument(
    "--use-gpu",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="Enable or disable GPU usage explicitly (default: auto-detect).",
)
args = parser.parse_args()
paths = resolve_dataset_paths(args)
DATA_ROOT = paths.data_root
STORAGE_ROOT = paths.storage_root
CHECKPOINT_EXPORT = paths.checkpoint_dir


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
    except Exception as exc:  # noqa: BLE001
        print(
            f"[WARN] Unable to auto-connect to Ray cluster via '{ray_address}': {exc}. "
            "Starting a local Ray runtime."
        )
        ray.init(ignore_reinit_error=True)


def get_visible_gpu_count() -> int:
    ensure_ray_connection()
    try:
        resources = ray.cluster_resources()
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] Unable to query Ray cluster resources: {exc}")
        resources = None
    if resources:
        gpu_total = resources.get("GPU", 0)
        try:
            return int(gpu_total)
        except (TypeError, ValueError):
            return int(float(gpu_total))
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def _detect_primary_interface() -> Optional[str]:
    try:
        route = subprocess.check_output(
            ["ip", "route", "get", "8.8.8.8"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] Unable to inspect default route for NCCL: {exc}")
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
        print(f"[INFO] NCCL_SOCKET_IFNAME set to '{iface}' for distributed training.")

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
        #transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.Resize((128, 128)),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    row["image"] = transform(row["image"])
    return row

# Step 3: Load labels.csv using pandas and convert it to a dictionary
labels_df = pd.read_csv(LABELS_CSV)
#print(labels_df.columns)  # Print column names to verify them

# Use 'Class' as the label column, as found in the CSV file
labels_dict = pd.Series(labels_df['Class'].values, index=labels_df['Part ID']).to_dict()

# Step 4: Define a function to add labels to the dataset rows based on filename

def add_label(row: Dict[str, Any]) -> Dict[str, Any]:
    part_id = row["filename"]
    row["label"] = 1 if labels_dict.get(part_id, None) == "OK" else 0  # Add label if exists, else set to None
    return row

def convert_to_torch(row: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    # Only convert the image tensor, ensure it's of type float32
    row["tensor"] = torch.tensor(row["image"], dtype=torch.float32)
    row["label"] = torch.tensor(row["label"], dtype=torch.long)  # Convert label to tensor as well
    return row

def filter_numerical_columns(row: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    # Only keep numerical columns that are needed for training
    return {key: row[key] for key in ["tensor", "label"]}

processed_image_ds = ray.data.read_images(str(VISIONLINE_DIR), mode="RGB", include_paths=True)\
    .map(transform_image)\
    .map(parse_filename)\
    .map(add_label)\
    .map(convert_to_torch)\
    .map(filter_numerical_columns)

def train_func(config: Dict):
    ensure_nccl_socket_ifname()
    start = 1
    lr = config["lr"]
    epochs = config["epochs"]
    batch_size = config["batch_size_per_worker"]

  
    model = resnet18(num_classes=2)
    num_ftrs = model.fc.in_features  # Get the number of input features for the fully connected layer
    model.fc = Linear(num_ftrs, 2)  # Replace the fully connected layer to match the number of classes (OK, NOK)

    # Prepare and wrap your model with DistributedDataParallel
    model = ray.train.torch.prepare_model(model)

    # Set up loss function and optimizer
    criterion = CrossEntropyLoss()  # Cross-entropy loss for classification
    if config["optimizer"] == "Adam":
        optimizer = Adam(model.parameters(), lr=lr)
    else:
        optimizer = SGD(model.parameters(), lr=lr)
    #scaler = torch.amp.GradScaler(enabled=torch.cuda.is_available())
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())



    '''
    # Get training and test dataset shards
    train_data_shard = train.get_dataset_shard("train")
    test_data_shard = train.get_dataset_shard("test")

    # Create dataloaders for train and test datasets
    
    train_dataloader = train_data_shard.iter_torch_batches(
        batch_size=batch_size, dtypes=torch.float32
    )
    '''
    
    # Get training and test dataset shards
    train_data_shard = train.get_dataset_shard("train")
    test_data_shard = train.get_dataset_shard("test")
    
    '''
    # Create dataloaders for train and test datasets
    train_dataloader = train_data_shard.iter_torch_batches(
        batch_size=batch_size, dtypes=torch.float32
    )
    test_dataloader = test_data_shard.iter_torch_batches(
        batch_size=batch_size, dtypes=torch.float32
    )
    
    #train_dataloader = ray.train.torch.prepare_data_loader(train_data_shard)
    #test_dataloader = ray.train.torch.prepare_data_loader(test_data_shard)
    '''
    checkpoint = train.get_checkpoint()
    if checkpoint:
        with checkpoint.as_directory() as checkpoint_dir:
            checkpoint_dict = torch.load(os.path.join(checkpoint_dir, "checkpoint.pt"))
            start = checkpoint_dict["epoch"] + 1
            model.load_state_dict(checkpoint_dict["model_state"])

    # Training loop
    for epoch in range(epochs):

        train_dataloader = train_data_shard.iter_torch_batches(
        batch_size=batch_size, dtypes=torch.float32
     )
        model.train() # Set model to training mode
        running_loss = 0.0
        train_loss = 0.0 #add
        total_images = 0 #add
        batch_count = 0
        batch_test_count = 0
        #if ray.train.get_context().get_world_size() > 1:
            #train_dataloader.sampler.set_epoch(epoch)

        # Training Step
        for batch in train_dataloader:
            # Ensure only numerical columns (tensor and label) are included in the batch
            images, labels = batch["tensor"].float(), batch["label"].long()
            num_images = images.shape[0]

            # Zero the parameter gradients
            optimizer.zero_grad()

            if torch.cuda.is_available():
                with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                    outputs = model(images)  # Forward pass
                    loss = criterion(outputs, labels)  # Compute the loss
                    #loss.backward() #add
                    #optimizer.step() #add
            else:
                outputs = model(images)  # Forward pass
                loss = criterion(outputs, labels)  # Compute the loss
                #loss.backward() #add
                #optimizer.step() #add

            loss.backward() #add
            optimizer.step() #add
            # Backward pass and optimize
            #scaler.scale(loss).backward()
            #scaler.step(optimizer)
            #scaler.update()

            train_loss += loss.item() * num_images #add
            total_images += num_images  #add
            batch_count += 1

        
        train_loss /= total_images #add
        metrics = {"loss": train_loss, "epoch": epoch}
        
        '''
        # Evaluation Step
        model.eval()  # Set model to evaluation mode
        total_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for batch in test_dataloader:
                images, labels = batch["tensor"].float(), batch["label"].long()
                outputs = model(images)
                loss = criterion(outputs, labels)
                total_loss += loss.item()

                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                batch_test_count += 1

        test_loss = total_loss / batch_test_count if batch_test_count > 0 else float('inf')
        accuracy = correct / total
        '''

        # Update Metrics
        metrics = {
            "train_loss": train_loss,
            "epoch": epoch,
            "lr": lr,
            "batch_size": batch_size,
            "num_workers": ray.train.get_context().get_world_size(),
            "use_gpu": torch.cuda.is_available(),
            "image number": num_images
        }


        with tempfile.TemporaryDirectory() as temp_checkpoint_dir:
            state_dict = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
            torch.save(
                state_dict,
                os.path.join(temp_checkpoint_dir, "model.pt")
            )
            ray.train.report(
                metrics=metrics,
                checkpoint=ray.train.Checkpoint.from_directory(temp_checkpoint_dir),
            )
        if ray.train.get_context().get_world_rank() == 0:
            print(metrics)

train_dataset, test_dataset = processed_image_ds.train_test_split(test_size=0.25, shuffle=True)

# [4] Define the training configuration.
total_batch_size = 32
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
    print("[WARN] GPU usage requested but Ray reports no cluster GPUs; falling back to CPU.")
    use_gpu = False
elif use_gpu and available_gpus and num_workers > available_gpus:
    print(
        f"[WARN] Requested {num_workers} GPU workers but only {available_gpus} GPUs are available in the Ray cluster. "
        f"Capping to {available_gpus}."
    )
    num_workers = max(1, available_gpus)
batch_size_per_worker = max(1, total_batch_size // num_workers)

#train_config = {
    #"lr": 1e-5,
    #"lr": tune.loguniform(1e-5, 1e-1),
    #"epochs": 12,
    #"batch_size_per_worker": total_batch_size // num_workers,
#}

train_config = {
    "lr": 1e-5,  # Learning rate range for tuning
    "epochs": 12,                       # Fixed number of epochs
    "batch_size_per_worker": batch_size_per_worker,        # Batch size for each worker
}

from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.optuna import OptunaSearch

#scheduler = ASHAScheduler(metric="train_loss", mode="min", grace_period=1)
optuna_search = OptunaSearch(metric="train_loss", mode="min")

from ray.tune.schedulers import HyperBandScheduler

scheduler = HyperBandScheduler(
    time_attr="training_iteration",
    metric="train_loss",
    mode="min"
)

# [5] Launch distributed training job.
trainer = TorchTrainer(
    train_loop_per_worker = train_func,
    #train_loop_config=train_config,
    datasets={"train": train_dataset, "test": test_dataset},
    scaling_config=ScalingConfig(
        num_workers=num_workers,
        use_gpu=use_gpu
    ),
    #run_config=RunConfig(
        #storage_path="/srv/nfs/kube-ray",
        #name="storage",
        #sync_config=ray.train.SyncConfig(sync_artifacts=True),
    #),
)


tuner = Tuner(trainer,
        param_space={
            "train_loop_config": {
                "lr": tune.loguniform(1e-5, 1e-2), #0.0005
                #"batch_size": tune.choice([32, 64, 128]),
                "optimizer": tune.choice(["Adam", "sgd"]),#adam
                "epochs": tune.choice([10, 18, 20]),#20
                "batch_size_per_worker": batch_size_per_worker,
            }
        },
        # specific tune metrics to collect and checkpoint
        # during trials
        tune_config=TuneConfig(
            #metric="train_loss",
            #mode="min",
            search_alg=optuna_search,
            scheduler=scheduler,
            num_samples=50
            ),
        run_config=RunConfig(checkpoint_config=CheckpointConfig(
                        num_to_keep=1, 
                        checkpoint_score_attribute="train_loss", 
                        checkpoint_score_order="min")
        )
    )


results = tuner.fit()

best_checkpoint = results.get_best_result(metric="train_loss", mode="min").checkpoint
print(best_checkpoint)

best_checkpoint.to_directory(str(CHECKPOINT_EXPORT))
#results = trainer.fit()

# Load the best checkpoint
'''
from ray.air.checkpoint import Checkpoint
best_checkpoint = Checkpoint.from_directory("srv/nfs/kube-ray/storage")
print(best_checkpoint)

# drop the label column
#predict_dataset = test_dataset.drop_columns(cols=["label"])

# Create our BatchPredictor from the best checkpoint obtained above after all the trials are finished
batch_predictor = BatchPredictor.from_checkpoint(
    checkpoint=best_checkpoint,
    predictor_cls=TorchPredictor,
    model=resnet18(num_classes=2),
    use_gpu=True
)

# Do prediction at scale over the entire batch
output: ray.data.Dataset = batch_predictor.predict(
    data=test_dataset, dtype=torch.float, 
    feature_columns=["image"], 
    keep_columns=["label"],
    num_gpus_per_worker=1,
)
'''

ray.shutdown()

# Load the trained model
#with result.checkpoint.as_directory() as checkpoint_dir:
    #model_state_dict = torch.load(os.path.join(checkpoint_dir, "model.pt"))
    #model = resnet18(num_classes=2)
    #model.load_state_dict(model_state_dict)
