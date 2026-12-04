"""
compare_automl.py v3 — comparaison persistence / constante / GARCH / HAR-OLS / FLAML.
Cible : ^GSPC_realized_vol.shift(-1), volatilité réalisée annualisée 21j.
Split temporel strict 80/20. Toutes les métriques logguées dans MLflow.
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

    # Cible : RV21 à J+1
    y = df[TARGET_COL].shift(-1).dropna()
    df = df.loc[y.index]

    # Features : on GARDE RV[t] (contemporain, la feature de persistence),
    # on ajoute les composantes HAR calculées à partir de RV[t].
    rv = df[TARGET_COL]
    df["RV_lag0"] = rv                       # = persistence feature
    df["RV_lag5"] = rv.rolling(5).mean()     # pas de shift : moyenne jusqu'à t inclus
    df["RV_lag21"] = rv.rolling(21).mean()

    X = df.select_dtypes(include="number")
    X = X.dropna(axis=1, how="all").fillna(method="ffill").fillna(0)

    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    n_test = len(y_test)
    logging.info(f"Train={len(X_train)}, Test={len(X_test)}, features={X.shape[1]}")

    results = {}

    # --- 1. Persistence ---
    persist_preds = X_test["RV_lag0"].values
    rmse_persist = float(np.sqrt(mean_squared_error(y_test, persist_preds)))
    results["Persistence"] = {"RMSE": round(rmse_persist, 4), "Type": "Naive"}
    logging.info(f"RMSE Persistence       : {rmse_persist:.4f}")

    # --- 2. Constante (moyenne train) ---
    const_preds = np.full(n_test, y_train.mean())
    rmse_const = float(np.sqrt(mean_squared_error(y_test, const_preds)))
    results["Constante"] = {"RMSE": round(rmse_const, 4), "Type": "Naive"}
    logging.info(f"RMSE Constante         : {rmse_const:.4f}")

    # --- 3. GARCH(1,1) annualisé ---
    returns_all = (df["^GSPC_log_return"] * 100).copy()
    returns_all.index = range(len(returns_all))
    garch = arch_model(returns_all, vol="GARCH", p=1, q=1, rescale=False)
    res = garch.fit(disp="off", last_obs=split_idx)
    forecasts = res.forecast(horizon=1, start=split_idx, reindex=False)
    garch_daily = np.sqrt(forecasts.variance.values.flatten())
    garch_preds = (garch_daily * ANNUALIZATION) / 100.0
    if len(garch_preds) < n_test:
        garch_preds = np.concatenate([garch_preds, np.full(n_test - len(garch_preds), np.nan)])
    elif len(garch_preds) > n_test:
        garch_preds = garch_preds[:n_test]
    rmse_garch = float(np.sqrt(mean_squared_error(y_test, garch_preds)))
    results["GARCH"] = {"RMSE": round(rmse_garch, 4), "Type": "Statistique"}
    logging.info(f"RMSE GARCH annualisé   : {rmse_garch:.4f}")

    # --- 4. HAR-OLS (baseline classique) ---
    har_cols = ["RV_lag0", "RV_lag5", "RV_lag21"]
    har = LinearRegression().fit(X_train[har_cols], y_train)
    har_preds = har.predict(X_test[har_cols])
    rmse_har = float(np.sqrt(mean_squared_error(y_test, har_preds)))
    results["HAR_OLS"] = {"RMSE": round(rmse_har, 4), "Type": "Statistique"}
    logging.info(f"RMSE HAR-OLS           : {rmse_har:.4f}")

    # --- 5. FLAML AutoML avec RV[t] + HAR ---
    automl = AutoML()
    automl.fit(
        X_train, y_train,
        task="regression",
        time_budget=180,
        metric="rmse",
        verbose=0,
        eval_method="cv",
        split_type="time",
    )
    flaml_preds = automl.predict(X_test)
    rmse_flaml = float(np.sqrt(mean_squared_error(y_test, flaml_preds)))
    results["AutoML_FLAML"] = {
        "RMSE": round(rmse_flaml, 4),
        "Type": "ML",
        "Best_Model": automl.best_estimator,
    }
    logging.info(f"RMSE FLAML             : {rmse_flaml:.4f} ({automl.best_estimator})")

    # --- 6. Log MLflow ---
    with mlflow.start_run(run_name="compare_v3_with_RVlag0"):
        mlflow.log_param("feature_set", "with_RV_current_and_HAR")
        mlflow.log_param("n_features", X.shape[1])
        mlflow.log_param("flaml_best_model", automl.best_estimator)
        for name, r in results.items():
            mlflow.log_metric(f"rmse_{name.lower()}", r["RMSE"])

    # --- 7. Sauvegarde ---
    Path("metrics").mkdir(exist_ok=True)
    with open("metrics/automl_comparison.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    logging.info("Rapport sauvegardé : metrics/automl_comparison.json")

    best = min(results.items(), key=lambda kv: kv[1]["RMSE"])
    logging.info(f">>> Meilleur modèle : {best[0]} (RMSE={best[1]['RMSE']})")


if __name__ == "__main__":
    compare_models()