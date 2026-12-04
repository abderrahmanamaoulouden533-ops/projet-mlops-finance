from pathlib import Path
import numpy as np
import pandas as pd

df = pd.read_csv(Path("data/processed/features.csv"), parse_dates=["Date"])
df = df.sort_values("Date").reset_index(drop=True)
df["target"] = df["^GSPC_realized_vol"].shift(-1)
df = df.dropna(subset=["target", "^GSPC_realized_vol"]).reset_index(drop=True)

y_true = df["target"].values
y_pers = df["^GSPC_realized_vol"].values
n = len(df)
train_end = int(n * 0.8)
y_mean = np.full(n, y_true[:train_end].mean())

def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

print(f"n={n}   train={train_end}   holdout={n-train_end}")
print(f"target:  mean={y_true.mean():.4f}  std={y_true.std():.4f}  min={y_true.min():.4f}  max={y_true.max():.4f}")
print(f"RMSE persistence (all)     : {rmse(y_true, y_pers):.4f}")
print(f"RMSE persistence (holdout) : {rmse(y_true[train_end:], y_pers[train_end:]):.4f}")
print(f"RMSE constante  (all)      : {rmse(y_true, y_mean):.4f}")
print(f"RMSE constante  (holdout)  : {rmse(y_true[train_end:], y_mean[train_end:]):.4f}")