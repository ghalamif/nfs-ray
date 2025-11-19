# Benchmark Suite

Benchmark Suite compares image preprocessing throughput across Ray Data, Dask, and Spark while sampling CPU and RAM footprints on the same workstation. Scripts focus on the Stanford Dogs subset staged beneath `/srv/nfs/kube-ray/benchmark/Images`.

## Workflow Snapshot

```mermaid
flowchart LR
    FS[/Stanford Dogs images/]
    Ray[Ray Data pipeline]
    Dask[Dask DataFrame]
    Spark[Spark Session]
    Tracker[psutil resource tracker]
    FS --> Ray
    FS --> Dask
    FS --> Spark
    Ray --> Results[(benchmark_results.pdf)]
    Dask --> Results
    Spark --> Results
    Tracker --> Results
```

`ray-data.py` walks through identical preprocessing for each framework, then produces a tri-panel PDF showing execution time, CPU consumption, and memory consumption.

## Running the Experiment
```bash
python ray-data.py
```
- Images are loaded recursively via `get_all_image_paths`.
- `load_and_process_image` resizes to `256x256`, converts to grayscale, and writes outputs to `/tmp/processed_images` for Spark validation.
- Resource tracking spawns a thread so timing numbers and hardware saturation stay aligned.

## Deliverables
- `benchmark_results.pdf`: stacked bar/line plots ready for slide decks.
- stdout logs enumerating sample image paths plus measured durations for every engine.

## Challenges and Mitigation
- **Slow cold start on Spark**: Use the tuned driver/executor memory flags already in the script to prevent `OutOfMemory` crashes.
- **Worker thrashing on Ray**: Limit Ray initialization to the local instance (`ray.init()`), or point `ray.init(address="auto")` toward a prepared cluster.
- **NFS pressure**: Copy hot shards to NVMe scratch if repeated benchmarking becomes necessary; the script references `output_dir` so location changes stay simple.
