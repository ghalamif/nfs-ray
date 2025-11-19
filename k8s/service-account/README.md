# Ray Service Account

Ray control-plane components run under `kuberay-service-account`, which is granted cluster-wide privileges so autoscaling and CRD management function correctly.

## RBAC Diagram

```mermaid
flowchart LR
    SA[kuberay-service-account]
    CRB[kuberay-service-account-binding]
    Role[cluster-admin]
    Cluster[Kubernetes cluster]
    SA --> CRB --> Role --> Cluster
```

## Manifest Contents
- ServiceAccount inside namespace `kube-ray`.
- ClusterRoleBinding referencing the same namespace and attaching the built-in `cluster-admin` role.

## Operational Notes
- Apply this manifest before installing the KubeRay operator or Ray cluster Helm charts so pods inherit the service account automatically.
- For restricted environments, downgrade from `cluster-admin` to a custom role that grants verbs on `rayclusters`, `pods`, `services`, `configmaps`, and `events`.

## Challenges
- **Namespace mismatch**: Ensure the namespace inside both the ServiceAccount and ClusterRoleBinding matches the namespace used by the Helm release; otherwise pods crash with RBAC errors.
- **Secret rotation**: Kubernetes automatically creates a token secret per service account; rotate tokens if the cluster enforces short-lived credentials.
