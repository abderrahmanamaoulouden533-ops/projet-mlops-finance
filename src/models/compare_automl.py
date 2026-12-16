"""
compare_automl.py v4 — comparaison persistence / GARCH lissé / HAR-OLS / FLAML.
Cible : ^GSPC_realized_vol.shift(-1), volatilité réalisée annualisée 21j.
Split temporel strict 80/20.
"""
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import mlflow
from arch import arch_model
from flaml import AutoML
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("finance-risk-forecast-v2")

TARGET_COL = "^GSPC_realized_vol"
ANNUALIZATION = float(np.sqrt(252))

def compare_models():
    df = pd.read_csv("data/processed/features.csv", index_col=0, parse_dates=True)
    y = df[TARGET_COL].shift(-1).dropna()
    df = df.loc[y.index]

    # Features HAR
    rv = df[TARGET_COL]
    df["RV_lag0"] = rv
    df["RV_lag5"] = rv.rolling(5).mean()
    df["RV_lag21"] = rv.rolling(21).mean()

    X = df.select_dtypes(include="number").fillna(method="ffill").fillna(0)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    n_test = len(y_test)

    results = {}

    # --- 1. GARCH(1,1) Lissé ---
    returns_all = (df["^GSPC_log_return"] * 100).copy()
    garch = arch_model(returns_all, vol="GARCH", p=1, q=1, rescale=False)
    res = garch.fit(disp="off", last_obs=split_idx)
    
    # On recupere la volatilite conditionnelle (train) et les previsions (test)
    cond_vol = res.conditional_volatility
    forecasts = res.forecast(horizon=1, start=split_idx, reindex=False)
    fcast_vol = np.sqrt(forecasts.variance.values.flatten())
    
    # On colle les deux pour avoir une serie continue
    full_vol = np.concatenate([cond_vol, fcast_vol])
    full_vol_annual = (full_vol * ANNUALIZATION) / 100.0
    
    # Lissage sur 21 jours
    garch_series = pd.Series(full_vol_annual)
    garch_smoothed = garch_series.rolling(21).mean()
    
    # Extraction de la periode de test (on retire les 21 jours de chauffe)
    garch_preds = garch_smoothed.iloc[split_idx:split_idx+n_test].values
    
    # On filtre les NaN
    valid = ~np.isnan(garch_preds)
    rmse_garch = float(np.sqrt(mean_squared_error(y_test[valid], garch_preds[valid])))
    results["GARCH_Smoothed"] = {"RMSE": round(rmse_garch, 4), "Type": "Statistique (Equitable)"}
    logging.info(f"RMSE GARCH (Lisse 21j) : {rmse_garch:.4f}")

    # --- 2. Persistence ---
    persist_preds = X_test["RV_lag0"].values
    rmse_persist = float(np.sqrt(mean_squared_error(y_test, persist_preds)))
    results["Persistence"] = {"RMSE": round(rmse_persist, 4), "Type": "Naive"}
    logging.info(f"RMSE Persistence       : {rmse_persist:.4f}")

    # --- 3. HAR-OLS ---
    har_cols = ["RV_lag0", "RV_lag5", "RV_lag21"]
    har = LinearRegression().fit(X_train[har_cols], y_train)
    har_preds = har.predict(X_test[har_cols])
    rmse_har = float(np.sqrt(mean_squared_error(y_test, har_preds)))
    results["HAR_OLS"] = {"RMSE": round(rmse_har, 4), "Type": "Statistique"}
    logging.info(f"RMSE HAR-OLS           : {rmse_har:.4f}")

    # --- 4. FLAML AutoML ---
    automl = AutoML()
    automl.fit(X_train, y_train, task="regression", time_budget=120, metric="rmse", verbose=0, split_type="time")
    flaml_preds = automl.predict(X_test)
    rmse_flaml = float(np.sqrt(mean_squared_error(y_test, flaml_preds)))
    results["AutoML_FLAML"] = {"RMSE": round(rmse_flaml, 4), "Type": "ML", "Best_Model": automl.best_estimator}
    logging.info(f"RMSE FLAML             : {rmse_flaml:.4f} ({automl.best_estimator})")

    # --- Log MLflow & Sauvegarde ---
    with mlflow.start_run(run_name="compare_v4_equitable"):
        for name, r in results.items():
            mlflow.log_metric(f"rmse_{name.lower()}", r["RMSE"])
            
    Path("metrics").mkdir(exist_ok=True)
    with open("metrics/automl_comparison.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    logging.info("Rapport sauvegarde : metrics/automl_comparison.json")

if __name__ == "__main__":
    compare_models()
