import pandas_datareader.data as web
import pandas as pd
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)

def fetch_fred():
    # Remplacez par votre cle API FRED (a creer gratuitement)
    FRED_API_KEY = "884637fb63fc3638795f06ae6ff07c7e"
    
    series = {
        "VIXCLS": "VIX",          # Indice de volatilite CBOE
        "DGS10": "10Y_Treasury",  # Taux a 10 ans
    }
    
    dfs = []
    for code, name in series.items():
        df = web.DataReader(code, "fred", start="2018-01-01", api_key=FRED_API_KEY)
        df.columns = [name]
        dfs.append(df)
    
    df = pd.concat(dfs, axis=1).dropna()
    out_dir = Path("data/raw")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "macro_fred.csv")
    logging.info(f"Donnees macro sauvegardees. Dimensions: {df.shape}")

if __name__ == "__main__":
    fetch_fred()
