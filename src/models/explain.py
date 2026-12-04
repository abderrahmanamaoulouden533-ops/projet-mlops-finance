import pandas as pd
import shap
import mlflow
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def explain_model():
    logging.info("Chargement des donnees et du modele...")
    df = pd.read_csv("data/processed/features.csv", index_col=0, parse_dates=True)
    
    # On reprend exactement les features utilisees pour l'entrainement
    X = df.drop(columns=[col for col in df.columns if "realized_vol" in col])
    
    # Pour ne pas ralentir le calcul, on prend un echantillon de 500 jours
    X_sample = X.sample(500, random_state=42)
    
    # Chargement du modele local (le champion)
    model = mlflow.sklearn.load_model("models/champion")
    
    # Creation de l'explainer SHAP (adapte aux modeles a base d'arbres)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    
    out_dir = Path("plots")
    out_dir.mkdir(exist_ok=True)
    
    # 1. Explication globale : Quelles features influencent le plus le modele ?
    logging.info("Generation du graphique global (Summary Plot)...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary.png")
    plt.close()
    
    # 2. Explication locale : Pourquoi cette prediction precise ? (Waterfall plot)
    logging.info("Generation du graphique local (Waterfall Plot)...")
    plt.figure(figsize=(10, 6))
    shap.plots._waterfall.waterfall_legacy(
        explainer.expected_value[0], 
        shap_values[0], 
        feature_names=X_sample.columns,
        show=False
    )
    plt.tight_layout()
    plt.savefig(out_dir / "shap_local.png")
    plt.close()

    # 3. Mesure d'ecart entre deux groupes (Volatilite reelle vs Faible)
    logging.info("Calcul de l'ecart d'importance entre deux groupes...")
    # On separe les jours ou la volatilite du S&P500 etait haute vs basse
    target = df["^GSPC_realized_vol"].loc[X_sample.index]
    high_vol_idx = target.nlargest(100).index
    low_vol_idx = target.nsmallest(100).index

    # On recupere les SHAP values pour ces deux groupes et on compare les moyennes absolues
    # (Pour simplifier, on utilise directement les valeurs du sample)
    shap_high = np.abs(shap_values[np.isin(X_sample.index, high_vol_idx)]).mean(axis=0)
    shap_low = np.abs(shap_values[np.isin(X_sample.index, low_vol_idx)]).mean(axis=0)

    diff_df = pd.DataFrame({
        "Feature": X_sample.columns,
        "Impact_Jours_Haute_Vol": shap_high,
        "Impact_Jours_Basse_Vol": shap_low,
        "Difference": shap_high - shap_low
    }).sort_values("Difference", ascending=False)
    
    diff_df.to_csv(out_dir / "shap_group_difference.csv", index=False)
    logging.info(f"Resultats sauvegardes dans {out_dir}/")

if __name__ == "__main__":
    explain_model()
