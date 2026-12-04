import pandas as pd
import numpy as np
from arch import arch_model
from flaml import AutoML
from sklearn.metrics import mean_squared_error
import logging
import json
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def compare_models():
    df = pd.read_csv("data/processed/features.csv", index_col=0, parse_dates=True)
    target_col = "^GSPC_realized_vol"
    y = df[target_col].shift(-1).dropna()
    X = df.drop(columns=[col for col in df.columns if "realized_vol" in col]).loc[y.index]
    
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    results = {}

    # --- 1. REFERENCE NAIVE : GARCH(1,1) ---
    logging.info("Entrainement de la reference naive (GARCH)...")
    
    # On force un RangeIndex pour eviter les bugs de indexation de arch
    returns_all = (X["^GSPC_log_return"] * 100).copy()
    returns_all.index = range(len(returns_all))
    
    garch = arch_model(returns_all, vol="GARCH", p=1, q=1, rescale=False)
    res = garch.fit(disp="off", last_obs=split_idx)
    
    # Prevision pour la periode de test
    forecasts = res.forecast(horizon=1, start=split_idx, reindex=False)
    
    # On extrait la variance, on prend la racine carree et on remet a l'echelle
    garch_preds = np.sqrt(forecasts.variance.values) / 100.0
    garch_preds = garch_preds.flatten()
    
    # Calcul du RMSE (on s'assure que les tailles correspondent)
    rmse_garch = np.sqrt(mean_squared_error(y_test.values, garch_preds))
    results["GARCH_Baseline"] = {"RMSE": round(rmse_garch, 4), "Type": "Statistique"}
    logging.info(f"RMSE GARCH (Baseline) : {rmse_garch:.4f}")

    # --- 2. AUTOML (FLAML) ---
    logging.info("Lancement d'AutoML (FLAML) - patientez 60 secondes...")
    automl = AutoML()
    automl.fit(X_train, y_train, task="regression", time_budget=60, metric="rmse", verbose=0)
    
    automl_preds = automl.predict(X_test)
    rmse_automl = np.sqrt(mean_squared_error(y_test, automl_preds))
    results["AutoML_FLAML"] = {"RMSE": round(rmse_automl, 4), "Type": "Machine Learning", "Best_Model": automl.best_estimator}
    logging.info(f"RMSE AutoML (FLAML) : {rmse_automl:.4f} (Modele: {automl.best_estimator})")

    # --- 3. SAUVEGARDE ---
    out_dir = Path("metrics")
    out_dir.mkdir(exist_ok=True)
    report_path = out_dir / "automl_comparison.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=4)
        
    logging.info(f"Rapport sauvegarde dans {report_path}")
    if rmse_automl < rmse_garch:
        logging.info(">>> VERDICT : Le modele AutoML bat la reference GARCH ! <<<")
    else:
        logging.info(">>> VERDICT : Le modele AutoML ne bat pas GARCH. <<<")

if __name__ == "__main__":
    compare_models()
