# Environment Setup Checklist

Install the training dependencies before running `run_ray_workflows.py`:

```bash
pip install -r requirements.txt
```

If `torch` or other packages are missing, `ray-train-data` and `ray-data-train-tune` scripts exit with `ModuleNotFoundError`. Install PyTorch binaries compatible with the local CUDA version.
