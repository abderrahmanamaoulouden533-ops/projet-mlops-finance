import json, logging
from pathlib import Path
import numpy as np
import pandas as pd
import mlflow
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

logging.basicConfig(level=logging.INFO)
mlflow.set_tracking_uri("sqlite:///mlflow.db")

FEATURES = ["RV_lag0", "RV_lag5", "RV_lag21", "VIX"]
TARGET = "^GSPC_realized_vol"

def compute_baseline_rmse(df: pd.DataFrame) -> float:
    """Recalcule le RMSE holdout HAR-X (split 80/20 + embargo 21j)."""
    rv = df[TARGET]
    df = df.copy()
    df["RV_lag0"] = rv
    df["RV_lag5"] = rv.rolling(5).mean()
    df["RV_lag21"] = rv.rolling(21).mean()

    y = df[TARGET].shift(-1).dropna()
    X = df[FEATURES].loc[y.index].dropna()
    y = y.loc[X.index]

    split = int(len(X) * 0.8)
    gap = 21
    X_tr, X_te = X.iloc[:split - gap], X.iloc[split:]
    y_tr, y_te = y.iloc[:split - gap], y.iloc[split:]

    model = LinearRegression().fit(X_tr, y_tr)
    preds = model.predict(X_te)
    return float(np.sqrt(mean_squared_error(y_te, preds)))

def monitor():
    df = pd.read_csv("data/processed/features.csv", index_col=0, parse_dates=True)
    rv = df[TARGET]
    df = df.copy()
    df["RV_lag0"] = rv
    df["RV_lag5"] = rv.rolling(5).mean()
    df["RV_lag21"] = rv.rolling(21).mean()

    y = df[TARGET].shift(-1).dropna()
    X = df[FEATURES].loc[y.index].dropna()
    y = y.loc[X.index]

    # Baseline : fichier JSON s'il existe, sinon recalcul
    baseline_path = Path("metrics/champion_metrics.json")
    if baseline_path.exists():
        baseline_rmse = json.loads(baseline_path.read_text(encoding="utf-8"))["holdout_rmse"]
        logging.info("Baseline lue depuis champion_metrics.json")
    else:
        baseline_rmse = compute_baseline_rmse(df)
        logging.info(f"champion_metrics.json absent : baseline recalculee = {baseline_rmse:.6f}")

    # Performance du champion sur les 60 derniers jours
    model = mlflow.sklearn.load_model("models/champion")
    last_n = min(60, len(X))
    preds = model.predict(X.iloc[-last_n:])
    rolling_rmse = float(np.sqrt(mean_squared_error(y.iloc[-last_n:], preds)))

    threshold = baseline_rmse * 1.25
    alert = rolling_rmse > threshold

    report = {
        "rolling_rmse_60d": round(rolling_rmse, 6),
        "baseline_holdout_rmse": round(baseline_rmse, 6),
        "threshold_alert": round(threshold, 6),
        "alert_triggered": bool(alert),
        "recommended_action": "ROLLBACK_OR_RETRAIN" if alert else "KEEP_CHAMPION",
        "window_days": last_n
    }
    Path("metrics").mkdir(exist_ok=True)
    Path("metrics/performance_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logging.info(f"Monitoring termine : {report}")

if __name__ == "__main__":
    monitor()
