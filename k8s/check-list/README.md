# GPU Checklist

GPU Checklist validates CUDA visibility and driver readiness before Ray pods land on a node.

## Process Outline

```mermaid
flowchart LR
    Nodes[kubectl node list]
    Script[gpu-cuda-check.bash]
    Pod[nvidia-smi test pod]
    Report[stdout validation]
    Nodes --> Script
    Script --> Pod
    Pod --> Report
```

## Files
- `gpu-cuda-check.bash`: iterates over every Kubernetes node, launches a short-lived container from `nvcr.io/nvidia/k8s/cuda-sample:vectoradd-cuda11.7.1-ubuntu20.04`, and prints `nvidia-smi` results.
- `nvidia-smi-test-pod.yaml`: standalone Pod manifest with GPU resource limits for manual checks.

## Usage
```bash
bash gpu-cuda-check.bash
kubectl apply -f nvidia-smi-test-pod.yaml
kubectl logs cuda-vectoradd
```
Logs quickly reveal driver mismatches or missing GPU quotas.

## Challenges and How to Mitigate Them
- **Heterogeneous driver versions**: Keep the CUDA sample image pinned to a version supported by every worker; the script can be extended with `--image` parameters when clusters mix GPU generations.
- **Insufficient RBAC**: Running `kubectl run` per node requires privileges on the kubeconfig used; bind a role that allows ephemeral Pod creation inside the testing namespace.
- **Stranded pods**: `kubectl run ... --rm` already prevents leftovers, yet network hiccups may leave `gpu-check` pods behind; `kubectl get pods -A | grep gpu-check` cleans them up.
