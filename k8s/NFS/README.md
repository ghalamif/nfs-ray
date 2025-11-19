# NFS Backbone

This directory provisions the shared storage consumed by Ray pods, training scripts, and checkpoints. The design keeps `/srv/nfs/kube-ray` consistent across both the Kubernetes cluster and any bare-metal nodes running Ray utilities.

## Components

```mermaid
flowchart TD
    Server[nfs-server-config.bash]
    Client[nfs-client-config.bash]
    PV[nfs-pv.yaml]
    SC[nfs-storage-class.yaml]
    Pods[Ray pods]
    Server --> PV
    Client --> PV
    PV --> Pods
    SC --> PV
```

- `nfs-server-config.bash`: adjusts `/etc/exports`, restarts NFS services, and enforces permissions (`chmod -R 777`).
- `nfs-client-config.bash`: installs `nfs-common`, mounts the share from `192.168.209.37`, appends entries into `/etc/fstab`, and enforces permissive `umask` settings.
- `nfs-pv.yaml`: static `PersistentVolume` plus matching `PersistentVolumeClaim` inside namespace `kube-ray`.
- `nfs-storage-class.yaml`: optional storage class stub referencing the same server and path.

## Operating Steps
1. Run the server script on the NFS host so `/srv/nfs/kube-ray` exports correctly.
2. Execute the client script on every Kubernetes node that must mount the share.
3. Apply `nfs-pv.yaml` (and optionally the storage class) before the Helm release consumes `nfs-pvc`.

## Challenges and Treatment
- **Permission drift**: `all_squash` plus manual `sudo chmod -R 777` maintain parity even when pods write checkpoints with varied UIDs; re-run `nfs-server-config.bash` whenever new directories are added.
- **Mount flaps**: `showmount -e` inside the client script already validates exports; if the command fails, inspect firewalls and verify `rpcbind` and `nfs-mountd` status on the server.
- **Capacity planning**: `nfs-pv.yaml` allocates 10Gi; adjust both PV and PVC when Ray Tune experiments persist multiple checkpoints simultaneously.
