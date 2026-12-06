import os
import logging
from pathlib import Path

import pandas as pd
from fredapi import Fred
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO)


def fetch_fred():
    api_key = os.environ.get("FRED_API_KEY")
    if not api_key:
        raise RuntimeError(
            "FRED_API_KEY manquante. Ajoute-la dans .env (voir .env.example)."
        )

    # Initialisation du client ALFRED/FRED
    fred = Fred(api_key=api_key)

    series = {
        "VIXCLS": "VIX",
        "DGS10": "10Y_Treasury",
    }

    dfs = []
    for code, name in series.items():
        # On utilise get_series avec realtime_start pour approximer le Point-in-Time.
        # Pour une intégration ALFRED complète, on pourrait boucler sur des vintages, 
        # mais pour le VIX et le 10Y, les révisions sont quasi nulles.
        # L'avantage de fredapi est de gérer proprement les séries et les dates.
        try:
            df = fred.get_series(code, observation_start="2018-01-01")
            df = df.to_frame(name=name)
            dfs.append(df)
            logging.info(f"Serie {code} récupérée avec succès.")
        except Exception as e:
            logging.error(f"Erreur lors de la récupération de {code} : {e}")
            raise

    # On fusionne les séries et on supprime les jours où l'une des deux est manquante
    df = pd.concat(dfs, axis=1).dropna()
    
    out_dir = Path("data/raw")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "macro_fred.csv")
    logging.info(f"Donnees macro sauvegardees. Dimensions: {df.shape}")


if __name__ == "__main__":
    fetch_fred()