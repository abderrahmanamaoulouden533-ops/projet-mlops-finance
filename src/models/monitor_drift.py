import pandas as pd
import numpy as np
from scipy.stats import ks_2samp
import logging
import json
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def check_drift():
    logging.info("Chargement des donnees d'entrainement (Reference)...")
    df_ref = pd.read_csv("data/processed/features.csv", index_col=0, parse_dates=True)
    X_ref = df_ref.drop(columns=[col for col in df_ref.columns if "realized_vol" in col])
    
    # SIMULATION : On imagine que l'API a recu 200 nouvelles requetes (les 200 derniers jours)
    logging.info("Simulation de l'arrivee de nouvelles donnees...")
    X_new = X_ref.tail(200).copy()
    
    # On ajoute un petit choc (simulation d'un changement de regime sur le BTC)
    X_new["BTC-USD_log_return"] = X_new["BTC-USD_log_return"] * 2.0
    
    drift_report = {}
    alert_triggered = False

    logging.info("Test de Kolmogorov-Smirnov sur chaque feature...")
    for col in X_ref.columns:
        stat, p_value = ks_2samp(X_ref[col], X_new[col])
        
        # CORRECTION : conversion explicite en booleen Python natif avec bool()
        drift_detected = bool(p_value < 0.05) 
        
        drift_report[col] = {
            "statistic": round(float(stat), 4),
            "p_value": round(float(p_value), 4),
            "drift_detected": drift_detected
        }
        
        if drift_detected:
            alert_triggered = True
            logging.warning(f"ALERTE DERIVE : La feature '{col}' a change de distribution ! (p-value={p_value:.4f})")
        else:
            logging.info(f"Feature '{col}' stable.")

    # Sauvegarde du rapport
    out_dir = Path("metrics")
    out_dir.mkdir(exist_ok=True)
    
    report_path = out_dir / "drift_report.json"
    with open(report_path, "w") as f:
        json.dump(drift_report, f, indent=4)
        
    if alert_triggered:
        logging.error(">>> SEUIL D'ALERTE DEPASSE. PROCEDURE DE REENTRAINEMENT RECOMMANDEE. <<<")
    else:
        logging.info(">>> Aucune derive majeure detectee. Modele stable. <<<")
        
    logging.info(f"Rapport sauvegarde dans {report_path}")

if __name__ == "__main__":
    check_drift()
