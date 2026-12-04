"""
Compare 3 variantes HAR sur le même holdout 80/20 :
  1) HAR pur       : RV_lag0, RV_lag5, RV_lag21
  2) HAR + VIX     : + VIX[t]
  3) HAR + VIX + 10Y : + 10Y_Treasury[t]
Aucun leakage : toutes les features sont connues à la fin du jour t.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

TARGET = "^GSPC_realized_vol"

df = pd.read_csv("data/processed/features.csv", index_col=0, parse_dates=True)
y = df[TARGET].shift(-1).dropna()
df = df.loc[y.index]

rv = df[TARGET]
df["RV_lag0"] = rv
df["RV_lag5"] = rv.rolling(5).mean()
df["RV_lag21"] = rv.rolling(21).mean()

variants = {
    "HAR_pure":     ["RV_lag0", "RV_lag5", "RV_lag21"],
    "HAR_VIX":      ["RV_lag0", "RV_lag5", "RV_lag21", "VIX"],
    "HAR_VIX_10Y":  ["RV_lag0", "RV_lag5", "RV_lag21", "VIX", "10Y_Treasury"],
}

for name, cols in variants.items():
    X = df[cols].dropna()
    yy = y.loc[X.index]
    split = int(len(X) * 0.8)
    X_tr, X_te = X.iloc[:split], X.iloc[split:]
    y_tr, y_te = yy.iloc[:split], yy.iloc[split:]

    model = LinearRegression().fit(X_tr, y_tr)
    preds = model.predict(X_te)
    rmse = float(np.sqrt(mean_squared_error(y_te, preds)))

    print(f"\n=== {name} ===")
    print(f"RMSE holdout : {rmse:.4f}")
    for col, coef in zip(cols, model.coef_):
        print(f"  coef[{col:14s}] = {coef: .6f}")
    print(f"  intercept      = {model.intercept_: .6f}")