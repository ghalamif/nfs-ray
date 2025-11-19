# Helm Defaults for Ray Cluster

`default-values.yaml` defines how the Ray head and worker groups run inside Kubernetes. Settings include GPU counts, autoscaler switches, PVC mounts, and environment hooks.

## Layout

```mermaid
flowchart TB
    Values[default-values.yaml]
    Head[HeadGroupSpec]
    Worker[WorkerGroupSpec]
    PVC[NFS PVC]
    Autoscaler[In-tree autoscaler]
    Values --> Head
    Values --> Worker
    Head --> PVC
    Worker --> PVC
    Head --> Autoscaler
```

## Key Sections
- **Image block**: uses `rayproject/ray-ml:latest-py311-gpu` so CUDA and ML dependencies stay aligned.
- **Head config**: enables in-tree autoscaling, sets CPU=3, memory=8Gi, mounts `/srv/nfs/kube-ray`, and exposes dashboard via `dashboard-host: 0.0.0.0`.
- **Worker config**: requests 5 CPUs, 16Gi RAM, a single GPU per replica, and allows scaling between 1 and 4 pods.
- **Volumes**: `log-volume` captures Ray session logs, while `nfs-volume` brings the shared dataset plus checkpoint storage into every pod.

## Customization Tips
- Override `ScalingConfig` values straight from Helm CLI: `helm upgrade raycluster kuberay/ray-cluster -f custom-values.yaml`.
- Additional worker groups can be enabled by flipping `additionalWorkerGroups.smallGroup.disabled` to `false` and adjusting resource profiles.
- Environment variables drop into `common.containerEnv` or per-group `containerEnv` arrays when proxies or custom metrics endpoints are required.

## Challenges
- **Memory pressure**: Running multiple Ray components on compact nodes can exhaust the default 8Gi; update both requests and limits together to avoid throttling.
- **PVC availability**: `nfs-pvc` must exist before Helm install; rely on `k8s/NFS/nfs-pv.yaml` to pre-provision or update the PVC name inside the values file.
- **Autoscaler permissions**: the service account defined here references `kuberay-service-account`; ensure the RBAC manifest under `service-account/` is applied first.
