# Ray Train Experiments

This folder keeps two variants of the Ray Train workflow. Both scripts share the same Ray Data preprocessing pipeline but explore different training loops and tuning strategies.

## Components

```mermaid
flowchart TD
    Images[/visionline images/]
    Labels[labels.csv]
    Dataset[Ray Dataset transforms]
    Trainer1[ray-data-train.py]
    Trainer2[train-test.py]
    Tune[Optuna + HyperBand]
    Checkpoints[(NFS storage)]
    Images --> Dataset
    Labels --> Dataset
    Dataset --> Trainer1
    Dataset --> Trainer2
    Trainer2 --> Tune
    Trainer1 --> Checkpoints
    Tune --> Checkpoints
```

### `ray-data-train.py`
- Uses `TorchTrainer` with `CrossEntropyLoss`, `Adam`, mixed precision via `torch.cuda.amp.GradScaler`, and distributed evaluation after every epoch.
- Splits the dataset into train/test via `train_test_split`, runs two workers with GPU acceleration, and writes checkpoints into `/srv/nfs/kube-ray`.

### `train-test.py`
- Adds checkpoint resume logic plus optimizer choice (Adam or SGD) tunable by Ray Tune.
- Integrates Optuna search with HyperBand scheduling to explore learning rates, epoch counts, and optimizer selections.
- Exports the best checkpoint into `/srv/nfs/kube-ray/storage/best-checkpoints` for serving use.

## Execution
```bash
python ray-data-train.py
python train-test.py
```
Ensure Ray is initialized with GPU visibility on the target machine or cluster.

### Latest Metrics

| Script | Invocation (abridged) | Log file | Train Loss | Test Loss | Test Accuracy |
| --- | --- | --- | --- | --- | --- |
| `ray-data-train.py` | `python3 run_ray_workflows.py ... train_baseline` | `ray_experiment_runs/20251120-053636_train_baseline.log` | `1.31e-4` | `0.329` | `95.8%` |

| Script | Summary Source | Best lr | Epochs | Val Accuracy | Val Loss |
| --- | --- | --- | --- | --- | --- |
| `train-test.py` (Optuna + HyperBand via Tune) | `ray_experiment_runs/20251120-053844_tune_summary.log` | `1e-4` | `10` | `0.9987` | `0.0280` |

The tuned configuration outperforms the plain training loop by roughly **+4 percentage points** in accuracy, so use it when throughput and GPU slots are available.

## Challenges and Mitigation
- **Autocast compatibility**: When GPUs are absent, the scripts gracefully fall back to CPU training by skipping AMP autocast; keep CUDA drivers consistent to avoid half-precision mismatches.
- **Checkpoint fanout**: Both scripts write many checkpoints; configure `CheckpointConfig(num_to_keep=1)` or move outputs to a versioned folder per experiment.
- **Data skew**: Visionline images may include imbalanced OK/NOK counts; consider adding `transforms.ColorJitter` or class weighting if accuracy drifts.
