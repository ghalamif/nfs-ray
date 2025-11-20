from ray.tune import ExperimentAnalysis
import pyarrow._fs as _pa_fs

# Ray Tune checkpoints pickled with older pyarrow versions expect a
# LocalFileSystem._reconstruct helper. Modern pyarrow removed it, so
# reintroduce a compatible shim before unpickling the trial metadata.
if not hasattr(_pa_fs.LocalFileSystem, "_reconstruct"):
    class _CompatLocalFileSystem(_pa_fs.LocalFileSystem):
        @staticmethod
        def _reconstruct(state=None):
            return _CompatLocalFileSystem()

    _pa_fs.LocalFileSystem = _CompatLocalFileSystem  # type: ignore[assignment]

analysis = ExperimentAnalysis("/home/farzangh/backup/coffee/coffee/ray_results/rayTuneTrain_2024-06-25_17-42-15")
df = analysis.dataframe(metric="val_loss", mode="min")

def resolve_column(possible_names):
    for name in possible_names:
        if name in df.columns:
            return name
    raise KeyError(f"None of the column aliases {possible_names} found in dataframe.")

lr_col = resolve_column(["config.lr", "config/lr"])
loss_col = resolve_column(["val_loss"])
acc_col = resolve_column(["val_accuracy"])
iter_col = resolve_column(["training_iteration"])

print(df[[lr_col, loss_col, acc_col, iter_col]])
print("Best config:", analysis.get_best_config(metric=loss_col, mode="min"))



 
import pandas as pd, pathlib
trial = pathlib.Path("/home/farzangh/backup/coffee/coffee/ray_results/TorchTrainer_2024-08-14_19-58-13").glob("TorchTrainer_*_2024-08-14_19-58-13")
df = pd.concat([pd.read_csv(p/"progress.csv").assign(trial=p.name) for p in trial])
print(df[["trial","training_iteration","loss","avg_loss","epoch"]])