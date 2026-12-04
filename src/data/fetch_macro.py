import os
import logging
from pathlib import Path

import pandas as pd
import pandas_datareader.data as web
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO)


def fetch_fred():
    api_key = os.environ.get("FRED_API_KEY")
    if not api_key:
        raise RuntimeError(
            "FRED_API_KEY manquante. Ajoute-la dans .env (voir .env.example). "
            "Ne jamais mettre la cle en dur dans le code."
        )

    series = {
        "VIXCLS": "VIX",          # Indice de volatilite CBOE
        "DGS10": "10Y_Treasury",  # Taux a 10 ans
    }

    dfs = []
    for code, name in series.items():
        df = web.DataReader(code, "fred", start="2018-01-01", api_key=api_key)
        df.columns = [name]
        dfs.append(df)

    df = pd.concat(dfs, axis=1).dropna()
    out_dir = Path("data/raw")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "macro_fred.csv")
    logging.info(f"Donnees macro sauvegardees. Dimensions: {df.shape}")


if __name__ == "__main__":
    fetch_fred()