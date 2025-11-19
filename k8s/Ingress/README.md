# Traefik IngressRoute

This manifest exposes the Ray dashboard running inside namespace `kube-ray` through Traefik with TLS enabled.

## Topology

```mermaid
flowchart LR
    Client[bread.faps.uni-erlangen.de]
    Traefik[Traefik EntryPoint web]
    Rule[Host & Path match]
    Service[raycluster-kuberay-head-svc:8265]
    Client --> Traefik --> Rule --> Service
```

## Manifest Notes
- Host header: `bread.faps.uni-erlangen.de` combined with `PathPrefix("/farzan")` narrows who receives the dashboard.
- TLS: `selfsigned-tls-secret-argocd-test` delivers termination; replace with production material if necessary.
- Backend: traffic terminates at the Ray head service `raycluster-kuberay-head-svc` inside namespace `kube-ray`.

## Challenges
- **Path rewriting**: Ray dashboard expects root-relative assets, so Traefik should be configured to preserve `/farzan` or rewrite to `/` depending on the release; Traefik middlewares can help if blank panels appear.
- **Certificate hygiene**: rotating the TLS secret requires a Traefik reload; schedule this before certificate expiry to avoid downtime.
- **Resource limits**: Traefik must be aware of namespace `kube-ray`; double-check RBAC bindings to prevent forbidden list/watch errors when Traefik inspects the service.
