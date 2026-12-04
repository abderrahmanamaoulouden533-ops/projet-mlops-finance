import pandas as pd
import numpy as np
import yaml
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def load_params():
    with open("params.yaml", "r") as f:
        return yaml.safe_load(f)

def build_features():
    params = load_params()
    tickers = params["data"]["tickers"]
    vol_window = params["features"]["vol_window"]
    
    logging.info("Chargement des donnees brutes...")
    df = pd.read_csv("data/raw/market_prices.csv", header=[0, 1], index_col=0, parse_dates=True)
    
    # On garde uniquement la colonne 'Close'
    df_close = df["Close"].copy()
    
    # CORRECTION : Remplir les jours feries/weekends avec la derniere valeur connue
    logging.info("Nettoyage des donnees manquantes (ffill)...")
    df_close = df_close.ffill()
    
    # Remplacer les eventuels 0 par NaN et refaire un ffill de securite
    df_close = df_close.replace(0, np.nan).ffill()
    
    features = pd.DataFrame(index=df_close.index)
    
    for ticker in tickers:
        # 1. Rendement logarithmique
        log_ret = np.log(df_close[ticker] / df_close[ticker].shift(1))
        features[f"{ticker}_log_return"] = log_ret
        
        # 2. Volatilite realisee (ecart-type glissant)
        vol = log_ret.rolling(window=vol_window).std() * np.sqrt(252) # annualisee
        features[f"{ticker}_realized_vol"] = vol
        
    # Suppression des NaN restants (uniquement les premieres lignes dues au shift)
    features = features.dropna()
    
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "features.csv"
    
    features.to_csv(out_file)
    logging.info(f"Features sauvegardees dans {out_file}")
    logging.info(f"Dimensions: {features.shape}")

if __name__ == "__main__":
    build_features()
