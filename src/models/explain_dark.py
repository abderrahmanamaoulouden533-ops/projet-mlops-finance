import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd, numpy as np, shap, mlflow, logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
FEATURES = ["RV_lag0", "RV_lag5", "RV_lag21", "VIX"]

def explain_dark():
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

    plt.rcParams.update({
        "figure.facecolor": "#161B22",
        "axes.facecolor": "#161B22",
        "savefig.facecolor": "#161B22",
        "text.color": "#E6EDF3",
        "axes.labelcolor": "#8B949E",
        "xtick.color": "#8B949E",
        "ytick.color": "#8B949E",
    })

    plt.figure(figsize=(10, 5.5))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary.png", dpi=150, facecolor="#161B22")
    plt.close()

    plt.figure(figsize=(8, 4.2))
    contrib = pd.Series(shap_values[0], index=X_sample.columns).sort_values()
    contrib.plot(kind="barh", color="#2EA043")
    plt.title("Contribution SHAP locale (HAR-X)", color="#E6EDF3")
    plt.xlabel("Impact sur la prédiction", color="#8B949E")
    plt.tight_layout()
    plt.savefig(out_dir / "shap_local.png", dpi=150, facecolor="#161B22")
    plt.close()
    logging.info("SHAP sombre regenere.")

if __name__ == "__main__":
    explain_dark()
