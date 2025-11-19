# Serve Logs

This folder preserves raw Ray Serve logs collected during inference sessions. Files such as `serve_835300.log` capture deployment lifecycle events, health probes, and request traces.

## Lifecycle

```mermaid
flowchart LR
    Deploy[ray-serve.py]
    Runtime[Serve runtime]
    Logs[(serve_*.log)]
    Analysis[Manual review]
    Deploy --> Runtime --> Logs --> Analysis
```

## Usage
- Keep the latest log file when rolling out new checkpoints to monitor prediction latencies and potential stack traces.
- Archive logs elsewhere before trimming the folder so that historical benchmarking data remains available.

## Challenges
- **Disk churn**: Serve logs can grow quickly; rotate files or pipe `serve run` output through a logging stack (Loki, Elastic, etc.) when running long-term services.
- **Sensitive payloads**: If requests include part identifiers or proprietary metadata, scrub the logs before sharing them outside the operations group.
