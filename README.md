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
python ray-train-data/train-test.py
python ray-serve/ray-serve.py          # Deploy inference service
python ray-serve/gradio_frontend.py    # Launch Gradio UI bound to Serve endpoint
```

## Challenges and Responses
- **Shared storage contention**: Use the cleanup logic at the top of `ray-data-train-tune.py` to prune checkpoint folders, then rely on the NFS mount plus PVC definitions inside `k8s/NFS` to sustain throughput.
- **GPU orchestration on Kubernetes**: `k8s/setup.sh` bootstraps the NVIDIA device plugin, service accounts, and Helm releases to give Ray pods full GPU visibility.
- **Hyperparameter churn**: Both training directories persist metrics via Tune and RunConfig; adopt the scheduler knobs already present in `train-test.py` to bound experiments.
- **Serving drift**: `ray-serve/ray-serve.py` reads `labels.csv` at request time so that predictions can be compared with ground truth; the log folder and benchmark suite help notice anomalies quickly.

This root guide keeps the tone close to field notes, highlighting how each directory supports the full Ray life cycle.
