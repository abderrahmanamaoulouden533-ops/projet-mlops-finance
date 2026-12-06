"""train_champion.py v2 — HAR-X (HAR + VIX) champion."""
import json
import logging
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("finance-risk-forecast-v2")

TARGET = "^GSPC_realized_vol"
FEATURES = ["RV_lag0", "RV_lag5", "RV_lag21", "VIX"]
AUTO_FEATURES = ["RV_lag0", "RV_lag5", "RV_lag21"]
USER_FEATURES = ["VIX"]


def main():
    df = pd.read_csv("data/processed/features.csv", index_col=0, parse_dates=True)
    y = df[TARGET].shift(-1).dropna()
    df = df.loc[y.index]

    rv = df[TARGET]
    df["RV_lag0"] = rv
    df["RV_lag5"] = rv.rolling(5).mean()
    df["RV_lag21"] = rv.rolling(21).mean()

    X = df[FEATURES].dropna()
    y = y.loc[X.index]

    split = int(len(X) * 0.8)
    gap = 21  # Embargo pour éviter le chevauchement de la fenêtre glissante RV_lag21
    X_tr, X_te = X.iloc[:split - gap], X.iloc[split:]
    y_tr, y_te = y.iloc[:split - gap], y.iloc[split:]

    model = LinearRegression().fit(X_tr, y_tr)
    rmse_holdout = float(np.sqrt(mean_squared_error(y_te, model.predict(X_te))))
    logging.info(f"HAR-X (HAR+VIX) holdout RMSE = {rmse_holdout:.4f}")

    with mlflow.start_run(run_name="champion_HAR_VIX"):
        mlflow.log_param("model_type", "HAR_VIX_OLS")
        mlflow.log_param("features", FEATURES)
        mlflow.log_param("split_idx", split)
        mlflow.log_metric("holdout_rmse", rmse_holdout)
        for name, coef in zip(FEATURES, model.coef_):
            mlflow.log_metric(f"coef_{name}", float(coef))
        mlflow.log_metric("intercept", float(model.intercept_))

        info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name="finance-vol-forecast",
        )
        model_uri = info.model_uri

    client = MlflowClient()
    versions = client.search_model_versions("name='finance-vol-forecast'")
    latest = max(versions, key=lambda v: int(v.version))
    client.set_registered_model_alias("finance-vol-forecast", "champion", latest.version)
    logging.info(f"Version {latest.version} promue @champion (URI: {model_uri})")

    out = Path("models/champion")
    if out.exists() and any(out.iterdir()):
        logging.error(f"{out} non vide. Archive-le avant de relancer (voir Etape 1).")
        return
    mlflow.sklearn.save_model(model, str(out))
    with open(out / "feature_schema.json", "w", encoding="utf-8") as f:
        json.dump({
            "features": FEATURES,
            "auto_features": AUTO_FEATURES,
            "user_features": USER_FEATURES,
            "target": TARGET,
            "holdout_rmse": rmse_holdout,
            "model_type": "HAR_VIX_OLS",
            "coefficients": dict(zip(FEATURES, [float(c) for c in model.coef_])),
            "intercept": float(model.intercept_),
        }, f, indent=2)
    logging.info(f"Champion exporte dans {out}/ (HAR-X, rmse={rmse_holdout:.4f})")


if __name__ == "__main__":
    main()