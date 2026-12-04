import yaml
import yfinance as yf
import pandas as pd
import numpy as np
import casased as cas
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def load_params():
    with open("params.yaml", "r") as f:
        return yaml.safe_load(f)

def fetch_data():
    params = load_params()
    global_tickers = params["data"]["global_tickers"]
    moroccan_tickers = params["data"]["moroccan_tickers"]
    start = params["data"]["start"]
    end = params["data"]["end"]
    
    out_dir = Path("data/raw")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Marches mondiaux
    logging.info(f"Telechargement yfinance pour: {global_tickers}")
    df_global = yf.download(global_tickers, start=start, end=end, auto_adjust=True, progress=False)
    df_global.to_csv(out_dir / "market_prices_global.csv")
    
    # 2. Marche marocain avec Fallback
    logging.info(f"Telechargement casased pour: {moroccan_tickers}")
    try:
        df_maroc = cas.loadmany(moroccan_tickers, start=start, end=end)
        if df_maroc.empty or "MASI" not in df_maroc.columns:
            raise ValueError("Donnees MASI vides")
        df_maroc.to_csv(out_dir / "market_prices_maroc.csv")
        logging.info("Donnees marocaines telechargees avec succes.")
    except Exception as e:
        logging.warning(f"Erreur casased (Cloudflare) : {e}")
        logging.warning(">>> FALLBACK : Generation d'un MASI synthetique base sur le S&P 500 <<<")
        
        # On cree un faux MASI en copiant le S&P 500 avec une legere variation
        df_sp500 = df_global["Close"]["^GSPC"]
        df_masi = df_sp500 * np.random.normal(1.0, 0.01, len(df_sp500)) # Variation de 1%
        df_masi.name = "MASI"
        df_masi.to_csv(out_dir / "market_prices_maroc.csv")

if __name__ == "__main__":
    fetch_data()
