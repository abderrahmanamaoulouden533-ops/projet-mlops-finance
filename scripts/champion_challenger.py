"""
champion_challenger.py
----------------------
Entraîne un challenger (HAR-X + 10Y_Treasury), le compare au champion
@champion sur le MÊME holdout, et promeut/révoque automatiquement.

Règle de promotion :
  - Challenger promeut @champion SEULEMENT si RMSE(challenger) < RMSE(champion) - 1%
  - Sinon : challenger devient @challenger, champion conservé
  - Chaque étape logge dans MLflow (runs comparables, traçabilité)

Démo de rollback incluse en sortie.
"""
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
MODEL_NAME = "finance-vol-forecast"
PROMOTION_THRESHOLD = 0.01  # le challenger doit battre le champion de > 1%

CHAMPION_FEATURES = ["RV_lag0", "RV_lag5", "RV_lag21", "VIX"]
CHALLENGER_FEATURES = ["RV_lag0", "RV_lag5", "RV_lag21", "VIX", "10Y_Treasury"]


def build_features(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    rv = df[TARGET]
    df["RV_lag0"] = rv
    df["RV_lag5"] = rv.rolling(5).mean()
    df["RV_lag21"] = rv.rolling(21).mean()
    return df[cols].dropna()


def rmse(model, X, y) -> float:
    return float(np.sqrt(mean_squared_error(y, model.predict(X))))


def get_current_champion_version(client: MlflowClient) -> str | None:
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
        return mv.version
    except Exception:
        return None


def main():
    df = pd.read_csv("data/processed/features.csv", index_col=0, parse_dates=True)
    y_full = df[TARGET].shift(-1).dropna()
    df = df.loc[y_full.index]

    X_champ = build_features(df, CHAMPION_FEATURES)
    X_chall = build_features(df, CHALLENGER_FEATURES)
    common_index = X_chall.index.intersection(y_full.index)
    X_champ = X_champ.loc[common_index]
    X_chall = X_chall.loc[common_index]
    y = y_full.loc[common_index]

    split = int(len(X_chall) * 0.8)
    y_tr, y_te = y.iloc[:split], y.iloc[split:]

    # --- Refit champion sur le même split (comparaison équitable) ---
    champion = LinearRegression().fit(X_champ.iloc[:split], y_tr)
    rmse_champ = rmse(champion, X_champ.iloc[split:], y_te)

    # --- Refit challenger ---
    challenger = LinearRegression().fit(X_chall.iloc[:split], y_tr)
    rmse_chall = rmse(challenger, X_chall.iloc[split:], y_te)

    improvement_pct = (rmse_champ - rmse_chall) / rmse_champ * 100
    promote = improvement_pct > PROMOTION_THRESHOLD * 100

    logging.info(f"Champion   (HAR-X)        RMSE = {rmse_champ:.4f}")
    logging.info(f"Challenger (HAR-X + 10Y)  RMSE = {rmse_chall:.4f}")
    logging.info(f"Amélioration challenger    = {improvement_pct:+.2f}%")
    logging.info(f"Seuil de promotion          = > +{PROMOTION_THRESHOLD*100:.1f}%")

    client = MlflowClient()
    current_version = get_current_champion_version(client)

    # --- Log MLflow ---
    with mlflow.start_run(run_name=f"challenger_{'PROMOTED' if promote else 'REJECTED'}"):
        mlflow.log_param("role", "challenger")
        mlflow.log_param("features", ",".join(CHALLENGER_FEATURES))
        mlflow.log_param("champion_version", current_version or "unknown")
        mlflow.log_param("promotion_decision", "PROMOTED" if promote else "REJECTED")
        mlflow.log_metric("rmse_champion", rmse_champ)
        mlflow.log_metric("rmse_challenger", rmse_chall)
        mlflow.log_metric("improvement_pct", improvement_pct)
        info = mlflow.sklearn.log_model(
            sk_model=challenger,
            name="model",
            registered_model_name=MODEL_NAME,
        )

    # --- Alias ---
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    latest = max(versions, key=lambda v: int(v.version))

    if promote:
        client.set_registered_model_alias(MODEL_NAME, "champion", latest.version)
        logging.info(f"🚀 CHALLENGER PROMU @champion (version {latest.version})")
        logging.info(f"   Rollback : set_registered_model_alias('{MODEL_NAME}', 'champion', '{current_version}')")
    else:
        client.set_registered_model_alias(MODEL_NAME, "challenger", latest.version)
        logging.info(f"🛑 CHALLENGER REJETÉ (version {latest.version} = @challenger)")
        logging.info(f"   Champion conservé : version {current_version}")

    # --- Rapport JSON ---
    report = {
        "champion_version": current_version,
        "challenger_version": latest.version,
        "rmse_champion": round(rmse_champ, 4),
        "rmse_challenger": round(rmse_chall, 4),
        "improvement_pct": round(improvement_pct, 2),
        "threshold_pct": PROMOTION_THRESHOLD * 100,
        "decision": "PROMOTED" if promote else "REJECTED",
        "challenger_features": CHALLENGER_FEATURES,
    }
    Path("metrics").mkdir(exist_ok=True)
    with open("metrics/champion_challenger.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logging.info("Rapport : metrics/champion_challenger.json")


if __name__ == "__main__":
    main()