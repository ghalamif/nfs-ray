# Ray Visionline Platform

Ray Visionline Platform coordinates ingestion, distributed training, benchmarking, and serving for industrial vision detection workloads that rely on Ray. Image tensors live on shared NFS storage under `/srv/nfs/kube-ray`, while CSV labels define OK versus NOK status for each `Part ID`.

## System Overview

```mermaid
flowchart TD
    Data[/Visionline Images/]
    Labels[labels.csv]
    Preproc[ray-data pipelines]
    Trainers[Ray Train + TorchTrainer]
    Tuners[Tune search spaces]
    Checkpoints[(NFS checkpoints)]
    Serving[Ray Serve + Gradio]
    Ops[K8s + GPU setup]
    Data --> Preproc
    Labels --> Preproc
    Preproc --> Trainers
    Preproc --> Tuners
    Trainers --> Checkpoints
    Tuners --> Checkpoints
    Checkpoints --> Serving
    Serving --> Ops
    Ops --> Trainers
```

## Directory Highlights
- `benchmark/`: comparative study between Ray Data, Dask, and Spark, including CPU and RAM traces.
- `k8s/`: manifests, scripts, and automation for GPU plugins, storage, ingress, and Ray jobs on Kubernetes.
- `ray-data-train-tune/`: end-to-end Ray Data loader with TorchTrainer tuning and checkpoint pruning.
- `ray-train-data/`: alternative trainer setups, including Optuna search and HyperBand scheduling.
- `ray-serve/`: Ray Serve deployment plus a Gradio client for online predictions.
- `serve/`: raw serve logs for tracing inferences.

Support scripts such as `train.py`, `trainnew.py`, and `ray-data.py` provide quick experiments or compatibility layers with earlier projects.

## Typical Flow
1. Prepare NFS space with `k8s/NFS` scripts so that `/srv/nfs/kube-ray` exposes both training data and checkpoint storage.
2. Validate GPU availability via `k8s/check-list` before pushing workloads.
3. Launch distributed training through `python ray-train-data/ray-data-train.py` or the more aggressive tuning runner under `ray-data-train-tune/`.
4. Export the best checkpoint into `/srv/nfs/kube-ray/storage/best-checkpoints` for inference.
5. Bring Ray Serve online with `python ray-serve/ray-serve.py` and expose it through Traefik ingress.

## Key Commands
```bash
python ray-data.py                     # Standalone data preparation sample
python ray-data-train-tune/ray-data-train-tune.py
python ray-train-data/ray-data-train.py
python ray-train-data/ray-data-train-optimized-overhead.py
python ray-train-data/train-test.py
python ray-serve/ray-serve.py          # Deploy inference service
python ray-serve/gradio_frontend.py    # Launch Gradio UI bound to Serve endpoint
```

## Running the Training Pipelines
- **Decide on storage**: all training scripts need `labels.csv` plus the `visionline/` tree under `--data-root` (defaults to `/srv/nfs/kube-ray`). Checkpoints are written to `<data-root>/storage` unless you override `--storage-root`.
- **Choose worker count**: pass `--num-workers N` (or export `RAY_NUM_WORKERS`) and optionally use `--use-gpu/--no-use-gpu`. When `RAY_ADDRESS` is set the scripts attach to that Ray cluster; otherwise a local runtime is bootstrapped.

### Optimized Ray Data trainer
```bash
python ray-train-data/ray-data-train-optimized-overhead.py \
  --data-root /srv/nfs/kube-ray \
  --storage-root /srv/nfs/kube-ray/storage \
  --num-workers 4 \
  --use-gpu
```
- Uses cached and augmented Ray Datasets plus AMP to minimize per-epoch overhead while reporting both train/test metrics.
- Storage contains trial checkpoints under `storage/`; export `RAY_STORAGE_ROOT` or pass `--storage-root` to keep them elsewhere (e.g., a faster NVMe path when experimenting locally).

### Tuning-oriented trainer with checkpoint pruning
```bash
python ray-data-train-tune/ray-data-train-tune.py \
  --data-root /srv/nfs/kube-ray \
  --storage-root /srv/nfs/kube-ray/storage \
  --keep-dir checkpoints \
  --num-workers 4 \
  --use-gpu
```
- Cleans every directory inside `--storage-root` except the chosen `--keep-dir` so make sure it points at a folder that is safe to preserve (defaults to `checkpoints`).
- Tune schedules multiple trials with the same dataset pipeline, exporting the best checkpoints to `<storage-root>/<keep-dir>` unless `RAY_CHECKPOINT_KEEP` changes it.

## Challenges and Responses
- **Shared storage contention**: Use the cleanup logic at the top of `ray-data-train-tune.py` to prune checkpoint folders, then rely on the NFS mount plus PVC definitions inside `k8s/NFS` to sustain throughput.
- **GPU orchestration on Kubernetes**: `k8s/setup.sh` bootstraps the NVIDIA device plugin, service accounts, and Helm releases to give Ray pods full GPU visibility.
- **Hyperparameter churn**: Both training directories persist metrics via Tune and RunConfig; adopt the scheduler knobs already present in `train-test.py` to bound experiments.
- **Serving drift**: `ray-serve/ray-serve.py` reads `labels.csv` at request time so that predictions can be compared with ground truth; the log folder and benchmark suite help notice anomalies quickly.

This root guide keeps the tone close to field notes, highlighting how each directory supports the full Ray life cycle.

## Prerequisites
- Dataset directory `/srv/nfs/kube-ray/visionline` and `labels.csv` must exist and be mounted before running any Ray Train or Tune job. Scripts will exit with `FileNotFoundError` otherwise.

## Local Dataset Overrides
- Every training script and `run_ray_workflows.py` now accept `--data-root` (and optionally `--storage-root`) so experiments can consume datasets from arbitrary locations, e.g. `python ray-train-data/ray-data-train.py --data-root ~/datasets/visionline`.
- The same paths can be supplied via environment variables: `RAY_DATA_ROOT`, `RAY_STORAGE_ROOT`, and `RAY_CHECKPOINT_EXPORT`.
- When `run_ray_workflows.py` receives these flags it forwards them to each experiment, allowing fully local runs without an active NFS mount.

## Latest Experiment Snapshots

### Ray Train Runs
| Experiment | Command (abridged) | Log file | Train Loss | Test Loss | Test Accuracy |
| --- | --- | --- | --- | --- | --- |
| Baseline TorchTrainer | `python3 run_ray_workflows.py ... train_baseline` | `ray_experiment_runs/20251120-053636_train_baseline.log` | `1.31e-4` | `0.329` | `95.8%` |

### Tune Highlights
| Source Log | Trial | lr | Epochs | Val Accuracy | Val Loss |
| --- | --- | --- | --- | --- | --- |
| `ray_experiment_runs/20251120-053844_tune_summary.log` | `rayTuneTrain_20359_00001` | `1e-4` | `10` | `0.9987` | `0.0280` |

### Comparison
- The tuned trial above improves validation accuracy by roughly **+4.0 percentage points** over the baseline test accuracy (0.9987 vs. 0.9583).
- Baseline training remains useful for regression tests because it delivers compact checkpoints quickly (~0.33 test loss) while requiring only one worker.
