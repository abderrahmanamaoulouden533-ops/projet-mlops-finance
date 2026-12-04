import yaml
import yfinance as yf
import pandas as pd
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def load_params():
    with open("params.yaml", "r") as f:
        return yaml.safe_load(f)

def fetch_data():
    params = load_params()
    tickers = params["data"]["tickers"]
    start = params["data"]["start"]
    end = params["data"]["end"]
    
    logging.info(f"Telechargement des donnees pour: {tickers} de {start} a {end or 'aujourd hui'}")
    
    # Telechargement avec auto_adjust=True (recommande par yfinance)
    data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    
    out_dir = Path("data/raw")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "market_prices.csv"
    
    data.to_csv(out_file)
    logging.info(f"Donnees sauvegardees dans {out_file}")
    logging.info(f"Dimensions: {data.shape}")

if __name__ == "__main__":
    fetch_data()
