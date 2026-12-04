import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
import yaml
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# 1. Configuration MLflow (SQLite)
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("finance-risk-forecast")

def load_data():
    df = pd.read_csv("data/processed/features.csv", index_col=0, parse_dates=True)
    
    # On cible la volatilite du S&P 500 a J+1 (shift -1)
    target_col = "^GSPC_realized_vol"
    y = df[target_col].shift(-1).dropna()
    
    # Les features sont toutes les autres colonnes, alignees sur y
    X = df.drop(columns=[col for col in df.columns if "realized_vol" in col])
    X = X.loc[y.index]
    
    return X, y

def run_experiment(X, y, n_estimators, max_depth):
    with mlflow.start_run():
        # Log des hyperparametres
        mlflow.log_param("model_type", "RandomForest")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        
        tscv = TimeSeriesSplit(n_splits=5)
        rmse_scores = []
        
        # Walk-forward validation
        for train_index, test_index in tscv.split(X):
            X_train, X_test = X.iloc[train_index], X.iloc[test_index]
            y_train, y_test = y.iloc[train_index], y.iloc[test_index]
            
            model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
            model.fit(X_train, y_train)
            
            preds = model.predict(X_test)
            rmse = np.sqrt(mean_squared_error(y_test, preds))
            rmse_scores.append(rmse)
            
        mean_rmse = np.mean(rmse_scores)
        mlflow.log_metric("mean_rmse", mean_rmse)
        print(f"Run: n_est={n_estimators}, max_depth={max_depth} -> RMSE={mean_rmse:.4f}")
        
        # Log du modele avec skops_trusted_types et le nouveau parametre 'name'
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

if __name__ == "__main__":
    logging.info("Chargement des donnees...")
    X, y = load_data()
    logging.info(f"Dimensions X: {X.shape}, y: {y.shape}")
    
    # 15 combinaisons pour generer 15 runs
    for n_estimators in [10, 50, 100]:
        for max_depth in [3, 5, 10, 15, 20]:
            run_experiment(X, y, n_estimators, max_depth)
