import pandas as pd
from evidently.legacy.report import Report
from evidently.legacy.metric_preset import DataDriftPreset
import logging

logging.basicConfig(level=logging.INFO)

def generate_drift_dashboard():
    # Donnees de reference (entrainement) et actuelles (simulees)
    df_ref = pd.read_csv("data/processed/features.csv", index_col=0, parse_dates=True)
    
    # Simulation : on prend les 200 derniers jours comme "nouvelles donnees"
    df_cur = df_ref.tail(200).copy()
    
    # On introduit une derive sur le BTC
    df_cur["BTC-USD_log_return"] *= 2.0
    
    logging.info("Generation du rapport Evidently (API Legacy)...")
    report = Report(metrics=[
        DataDriftPreset()
    ])
    
    report.run(reference_data=df_ref, current_data=df_cur)
    
    # Sauvegarde en HTML
    report.save_html("drift_dashboard.html")
    logging.info("Dashboard de derive genere avec succes : drift_dashboard.html")

if __name__ == "__main__":
    generate_drift_dashboard()
