import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def evaluate_features(X, y, feature_names):
    tscv = TimeSeriesSplit(n_splits=5)
    rmse_scores = []
    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        model = RandomForestRegressor(n_estimators=50, max_depth=5, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        rmse_scores.append(np.sqrt(mean_squared_error(y_test, preds)))
    return np.mean(rmse_scores)

def run_ablation():
    logging.info("Chargement des donnees...")
    df = pd.read_csv("data/processed/features.csv", index_col=0, parse_dates=True)
    target = df["^GSPC_realized_vol"].shift(-1).dropna()
    
    # Toutes les features
    X_all = df.drop(columns=[c for c in df.columns if "realized_vol" in c]).loc[target.index]
    
    # 1. Modele de base (Prix uniquement)
    price_cols = [c for c in X_all.columns if "log_return" in c]
    X_base = X_all[price_cols]
    
    # 2. Modele avec Macro (Prix + VIX + Treasury)
    macro_cols = ["VIX", "10Y_Treasury"]
    X_macro = X_all[price_cols + macro_cols]
    
    # 3. Modele complet (Prix + Macro + Sentiment)
    X_full = X_all
    
    logging.info("Evaluation 1/3 : Modele de base (Prix uniquement)...")
    rmse_base = evaluate_features(X_base, target, price_cols)
    
    logging.info("Evaluation 2/3 : Modele avec variables Macro...")
    rmse_macro = evaluate_features(X_macro, target, price_cols + macro_cols)
    
    logging.info("Evaluation 3/3 : Modele complet (Prix + Macro + Geo)...")
    rmse_full = evaluate_features(X_full, target, X_full.columns)
    
    logging.info("\n--- RESULTATS DE L'ABLATION ---")
    logging.info(f"Prix uniquement         : RMSE = {rmse_base:.4f}")
    logging.info(f"Prix + Macro            : RMSE = {rmse_macro:.4f}")
    logging.info(f"Prix + Macro + Geo      : RMSE = {rmse_full:.4f}")
    
    improvement = ((rmse_base - rmse_full) / rmse_base) * 100
    logging.info(f"\n>>> Gain de performance total : {improvement:.2f} % de reduction du RMSE <<<")

if __name__ == "__main__":
    run_ablation()
