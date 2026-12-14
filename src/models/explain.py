import pandas as pd
import numpy as np
import shap
import mlflow
import matplotlib.pyplot as plt
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)

FEATURES = ["RV_lag0", "RV_lag5", "RV_lag21", "VIX"]

def explain_model():
    logging.info("Chargement des donnees et du modele HAR-X...")
    df = pd.read_csv("data/processed/features.csv", index_col=0, parse_dates=True)

    rv = df["^GSPC_realized_vol"]
    df["RV_lag0"] = rv
    df["RV_lag5"] = rv.rolling(5).mean()
    df["RV_lag21"] = rv.rolling(21).mean()

    X = df[FEATURES].dropna()
    X_sample = X.sample(min(500, len(X)), random_state=42)

    model = mlflow.sklearn.load_model("models/champion")
    explainer = shap.LinearExplainer(model, X_sample)
    shap_values = explainer.shap_values(X_sample)

    out_dir = Path("plots")
    out_dir.mkdir(exist_ok=True)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4))
    contrib = pd.Series(shap_values[0], index=X_sample.columns).sort_values()
    contrib.plot(kind="barh", color="#00E676")
    plt.title("Contribution SHAP locale (1 observation HAR-X)")
    plt.tight_layout()
    plt.savefig(out_dir / "shap_local.png", dpi=150)
    plt.close()

    target = df["^GSPC_realized_vol"].loc[X_sample.index]
    high_idx = target.nlargest(100).index
    low_idx = target.nsmallest(100).index
    shap_high = np.abs(shap_values[X_sample.index.isin(high_idx)]).mean(axis=0)
    shap_low = np.abs(shap_values[X_sample.index.isin(low_idx)]).mean(axis=0)

    diff_df = pd.DataFrame({
        "Feature": X_sample.columns,
        "Impact_Haute_Vol": shap_high,
        "Impact_Basse_Vol": shap_low,
        "Difference": shap_high - shap_low
    }).sort_values("Difference", ascending=False)

    Path("metrics").mkdir(exist_ok=True)
    diff_df.to_csv("metrics/shap_group_difference.csv", index=False)
    diff_df.to_csv("plots/shap_group_difference.csv", index=False)
    logging.info("SHAP HAR-X regenere dans plots/ et metrics/.")

if __name__ == "__main__":
    explain_model()
