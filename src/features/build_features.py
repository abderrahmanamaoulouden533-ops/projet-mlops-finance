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
    global_tickers = params["data"]["global_tickers"]
    moroccan_tickers = params["data"]["moroccan_tickers"]
    vol_window = params["features"]["vol_window"]
    
    logging.info("Chargement des donnees globales...")
    df_global = pd.read_csv("data/raw/market_prices_global.csv", header=[0, 1], index_col=0, parse_dates=True)
    df_close_global = df_global["Close"].copy().ffill()
    df_close_global.index = df_close_global.index.normalize()
    
    features = pd.DataFrame(index=df_close_global.index)
    
    # 1. Features pour les marches mondiaux
    for ticker in global_tickers:
        log_ret = np.log(df_close_global[ticker] / df_close_global[ticker].shift(1))
        features[f"{ticker}_log_return"] = log_ret
        features[f"{ticker}_realized_vol"] = log_ret.rolling(window=vol_window).std() * np.sqrt(252)
        
    # 2. Features pour le marche marocain (si les donnees existent)
    logging.info("Chargement des donnees marocaines...")
    try:
        df_maroc = pd.read_csv("data/raw/market_prices_maroc.csv", index_col=0, parse_dates=True)
        if not df_maroc.empty:
            # casased retourne generalement les colonnes directement (pas de MultiIndex)
            if "Close" in df_maroc.columns:
                df_close_maroc = df_maroc["Close"].ffill()
            else:
                df_close_maroc = df_maroc.ffill() # Si pas de colonne Close, on prend tout
                
            df_close_maroc.index = df_close_maroc.index.normalize()
            
            for ticker in moroccan_tickers:
                if ticker in df_close_maroc.columns:
                    log_ret = np.log(df_close_maroc[ticker] / df_close_maroc[ticker].shift(1))
                    # On ajoute les features marocaines en les alignant sur l'index global
                    features[f"{ticker}_log_return"] = log_ret
                    features[f"{ticker}_realized_vol"] = log_ret.rolling(window=vol_window).std() * np.sqrt(252)
    except Exception as e:
        logging.warning(f"Impossible d'integrer les donnees marocaines : {e}")
        
    # 3. Fusion Macro et Geo
    df_macro = pd.read_csv("data/raw/macro_fred.csv", index_col=0, parse_dates=True)
    df_macro.index = df_macro.index.normalize()
    features = features.join(df_macro, how="left").ffill()
    
    df_geo = pd.read_csv("data/raw/geopolitical_sentiment.csv", index_col=0, parse_dates=True)
    df_geo.index = df_geo.index.normalize()
    features = features.join(df_geo, how="left")
    
    features["sentiment_score"] = features["sentiment_score"].fillna(0.0)
    
    # Suppression des NaN (il faut garder uniquement les jours ou le MASI et le S&P existent)
    features = features.dropna()
    
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    features.to_csv(out_dir / "features.csv")
    logging.info(f"Features sauvegardees. Dimensions: {features.shape}")

if __name__ == "__main__":
    build_features()
