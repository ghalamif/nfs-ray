# Ray Data Train + Tune

`ray-data-train-tune.py` orchestrates the full workflow from dataset cleanup to distributed training, hyperparameter search, and checkpoint export using Ray Data and Ray Train.

## Pipeline

```mermaid
flowchart LR
    Clean[Prune NFS storage]
    Dataset[ray.data.read_images]
    Aug[Friendly transforms + filename parsing]
    Labels[labels.csv]
    Trainer[TorchTrainer]
    Tune[ray.tune.Tuner]
    Checkpoints[/srv/nfs/kube-ray/storage]
    Clean --> Dataset
    Dataset --> Aug
    Labels --> Aug
    Aug --> Trainer
    Trainer --> Tune
    Tune --> Checkpoints
```

## Highlights
- Cleans `/srv/nfs/kube-ray/storage` while retaining the `checkpoints` directory to prevent stale artifacts from filling the share.
- Applies `transforms.RandomHorizontalFlip`, `RandomRotation`, resizing, and normalization before converting to tensors.
- Uses `ray.data.Dataset` shards for both training and evaluation, meaning preprocessing stays distributed.
- Wraps `resnet18` inside `ray.train.torch.prepare_model`, enabling DistributedDataParallel with AMP.
- Reports metrics and checkpoints from every epoch through `ray.train.report`, allowing Tune to compare trials easily.

## Running
```bash
python ray-data-train-tune.py
```
Configuration values inside the script set learning rate grid, number of epochs, and Ray scaling preferences. Adjust the search space under `search_space` and the `ScalingConfig` block for different GPU layouts.

### Latest Grid Results

| Summary Log | Trial | lr | Epochs | Batch Size/Worker | Val Accuracy | Val Loss |
| --- | --- | --- | --- | --- | --- | --- |
| `ray_experiment_runs/20251120-053844_tune_summary.log` | `rayTuneTrain_20359_00001` | `1e-4` | `10` | `16` | `0.9987` | `0.0280` |

This grid run beats the baseline TorchTrainer accuracy by roughly **+4 percentage points** while keeping the loss an order of magnitude lower (0.028 vs. ~0.33).

## Challenges
- **NFS housekeeping**: The top-of-file cleanup removes everything within `/srv/nfs/kube-ray/storage` except `checkpoints`; ensure this behavior fits the retention policy before executing on production storage.
- **Large CSV joins**: `labels.csv` maps into a dictionary via pandas; extremely large label files may require chunked reads or direct Ray Dataset joins.
- **Checkpoint size**: Each temporary checkpoint writes `model.pt`; monitor disk quotas and consider `checkpoint_config=CheckpointConfig(num_to_keep=1)` if the default is too generous.
