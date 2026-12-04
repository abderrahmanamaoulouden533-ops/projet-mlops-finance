import pandas as pd
import numpy as np
from arch import arch_model
from flaml import AutoML
from sklearn.metrics import mean_squared_error
import logging

logging.basicConfig(level=logging.INFO)

def compare_models():
    # Chargement des donnees (features enrichies)
    df = pd.read_csv("data/processed/features.csv", index_col=0, parse_dates=True)
    
    # On aligne les donnees macro (si disponibles)
    try:
        macro = pd.read_csv("data/raw/macro_fred.csv", index_col=0, parse_dates=True)
        df = df.join(macro, how="inner")
    except FileNotFoundError:
        logging.warning("Donnees macro non trouvees, on continue sans.")
    
    target = df["^GSPC_realized_vol"].shift(-1).dropna()
    X = df.drop(columns=[c for c in df.columns if "realized_vol" in c]).loc[target.index]
    
    # Split temporel strict (80% train, 20% test)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = target.iloc[:split_idx], target.iloc[split_idx:]
    
    # 1. Reference naive : GARCH(1,1) sur les rendements
    # Note : GARCH modelise la variance conditionnelle, on utilise les rendements
    returns = X_train["^GSPC_log_return"] * 100  # GARCH est sensible a l'echelle
    garch = arch_model(returns, vol="GARCH", p=1, q=1)
    res = garch.fit(disp="off")
    # Prevision de la volatilite pour le test (simplifie)
    # ... (implementation detaillee a suivre)
    
    # 2. AutoML (FLAML) sur les features
    automl = AutoML()
    automl.fit(X_train, y_train, task="regression", time_budget=60)
    preds = automl.predict(X_test)
    rmse_automl = np.sqrt(mean_squared_error(y_test, preds))
    
    logging.info(f"RMSE AutoML: {rmse_automl:.4f}")
    logging.info(f"Meilleur modele AutoML: {automl.best_estimator}")

if __name__ == "__main__":
    compare_models()
