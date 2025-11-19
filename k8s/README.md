# Kubernetes Orchestration

This folder curates everything required to deploy Ray on Kubernetes with GPU workloads, including Helm values, ingress definitions, service accounts, storage scripts, and readiness checks.

## Control Flow

```mermaid
flowchart TD
    A[GPU sanity checks] --> B[NFS provisioning]
    B --> C[Service account + RBAC]
    C --> D[KubeRay operator]
    D --> E[Ray cluster Helm chart]
    E --> F[Ray jobs & ingress]
```

## Main Assets
- `setup.sh`: orchestrates NVIDIA device plugin installation, namespace creation, service-account bootstrapping, Ray operator deployment, cluster install, upgrades, and teardown.
- `check-list/`: health probes verifying CUDA visibility across nodes.
- `NFS/`: scripts and manifests for `/srv/nfs/kube-ray` plus RBAC-safe storage classes.
- `kube-ray/`: Helm defaults that mount NFS into head and worker pods, enable autoscaling, and size GPU resources.
- `service-account/`: RBAC granting `cluster-admin` to the Ray control plane.
- `ray-job/`: job templates for remote submissions via the dashboard or CLI.
- `Ingress/`: Traefik route mapping the dashboard to an external hostname.

## Using `setup.sh`
```bash
./setup.sh nvidia          # GPU operator install
./setup.sh create          # Namespace, service account, operator, cluster
./setup.sh cluster-update  # Helm upgrade path
./setup.sh destroy         # Clean exit
```
Flags such as `manual` allow custom manifests when Helm defaults need overrides.

## Operational Challenges
- **GPU admission**: Script labels the `gpu-operator` namespace with the necessary pod security level so device plugins stay schedulable.
- **Storage lifecycle**: PV/PVC pairs rely on static IP `192.168.209.37`; adjust `nfs-pv.yaml` plus `nfs-client-config.bash` when infrastructure changes.
- **Ingress hardening**: TLS secret `selfsigned-tls-secret-argocd-test` already referenced inside the manifest; rotate certificates through Traefik when promoting to production.
