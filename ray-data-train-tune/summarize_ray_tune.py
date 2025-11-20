import os
import json
import pandas as pd

ROOT = "/home/farzangh/backup/coffee/coffee/ray_results"   

rows = []
for root, dirs, files in os.walk(ROOT):
    if "progress.csv" in files and "params.json" in files:
        progress_path = os.path.join(root, "progress.csv")
        params_path = os.path.join(root, "params.json")

        df = pd.read_csv(progress_path)

        # take the best val_accuracy row (or last row if no val)
        if "val_accuracy" in df.columns:
            best_row = df.loc[df["val_accuracy"].idxmax()]
        else:
            best_row = df.iloc[-1]

        with open(params_path) as f:
            params = json.load(f)

        rows.append({
            "trial": os.path.basename(root),
            "lr": params.get("lr"),
            "num_epochs": params.get("num_epochs"),
            "val_accuracy": best_row.get("val_accuracy"),
            "val_loss": best_row.get("val_loss"),
            "train_loss": best_row.get("loss"),
            "training_iteration": best_row.get("training_iteration"),
            "time_since_restore": best_row.get("time_since_restore"),
        })

summary = pd.DataFrame(rows)
print(summary)
summary.to_csv("ray_tune_summary.csv", index=False)

valid = summary[
    (summary["num_epochs"] == 10) &
    summary["training_iteration"].notnull() &
    summary["val_accuracy"].notnull()
]

valid = valid.sort_values("val_accuracy", ascending=False)
valid.to_csv("ray_tune_summary-1.csv", index=False)
print(valid)


best = summary.loc[summary["val_accuracy"].idxmax()]
print(best)

summary_display = summary[["lr", "val_loss", "val_accuracy", "training_iteration"]]
summary_display.round(4).to_csv("ray_tune_table_for_thesis.csv", index=False)