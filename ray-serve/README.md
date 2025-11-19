# Ray Serve Deployment

This directory exposes trained checkpoints through Ray Serve and offers a Gradio front-end for manual validation.

## Data Flow

```mermaid
flowchart LR
    Client[Gradio UI]
    HTTP[HTTP POST /ImageModel]
    Serve[Ray Serve deployment]
    Model[ResNet18 checkpoint]
    Labels[labels.csv]
    Response[Prediction + match flag]
    Client --> HTTP --> Serve
    Serve --> Model
    Serve --> Labels
    Serve --> Response --> Client
```

## `ray-serve.py`
- Creates a deployment class `ImageModel` with lazy device selection (GPU preferred).
- Loads `/srv/nfs/kube-ray/storage/best-checkpoints/model.pt` and rewires the `resnet18` head to two classes.
- Applies the same preprocessing pipeline as training, ensuring consistent normalization.
- Reads `labels.csv` during initialization and attaches the true label to each prediction for inline QA checks.
- Returns probabilities plus a textual match indicator, logging every inference.

## `gradio_frontend.py`
- Accepts an uploaded image and a manual `f_name` (part identifier).
- Sends a JSON payload with hex-encoded bytes to the Ray Serve endpoint (`http://127.0.0.1:8000/ImageModel`).
- Displays predicted class, probabilities (mapped to NOK/OK), and match status using colored HTML spans.

## Launch Sequence
```bash
python ray-serve.py
python gradio_frontend.py
```
Configure Ray Serve to bind to the network interface that Traefik or other ingress controllers route to.

## Challenges
- **Checkpoint drift**: Keep the server pointed to the freshest checkpoint (script defaults to `best-checkpoints`); stale weights reduce QA accuracy.
- **Latency spikes**: Preprocessing uses `RandomHorizontalFlip` and `RandomRotation`; disable randomness if deterministic inference is required.
- **Label lookup errors**: CSV names must match the `image_name` plus `.png`; the frontend already allows manual overrides, so maintain CSV hygiene.
