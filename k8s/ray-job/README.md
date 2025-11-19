# Ray Job Launchers

This folder contains both the Kubernetes Job manifest and the Python Job Submission Client used to interact with a running Ray cluster.

## Interaction Map

```mermaid
flowchart LR
    UserCode[train.py]
    Client[ray-job.py]
    Dashboard[Ray dashboard 8265]
    JobCR[ray-job.yaml]
    Cluster[RayCluster]
    UserCode --> Client
    Client --> Dashboard
    JobCR --> Cluster
    Cluster --> Dashboard
```

## Files
- `ray-job.py`: submits `python train.py` to the head node via `JobSubmissionClient("http://127.0.0.1:8265")`, polls for success/failure, and prints cluster logs.
- `ray-job.yaml`: Kubernetes Job sample referencing a custom container image plus `runtimeEnvYAML` to install dependencies (`torch`, `PIL`, `pandas`, `numpy`, `ray[default]`).

## Usage Hints
```bash
python ray-job.py                     # Requires dashboard endpoint reachability
kubectl apply -f ray-job.yaml         # Runs the workload inside namespace kube-ray
```
Adjust the container image, commands, and runtime environment according to the training script located in repository root.

## Challenges
- **Networking**: When the dashboard is behind Traefik, use the head service ClusterIP or port-forward to keep the Job Submission Client inside the trusted network.
- **Dependency drift**: The runtime environment block ensures pip installs happen before the entrypoint runs; pin versions there to match what the offline environment used.
- **Long-lived jobs**: Tune or training actions may exceed default Job TTL; pair the manifest with `backoffLimit` and `ttlSecondsAfterFinished` when running at scale.
