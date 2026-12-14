import yfinance as yf
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)

def get_latest_vix() -> float:
    """Recupere le niveau de cloture du VIX le plus recent via yfinance."""
    try:
        vix = yf.Ticker("^VIX")
        # On recupere les 2 derniers jours pour avoir la derniere cloture
        hist = vix.history(period="5d")
        if hist.empty:
            raise ValueError("Pas de donnees VIX disponibles.")
        latest_vix = hist['Close'].iloc[-1]
        logging.info(f"VIX recupere en direct : {latest_vix:.2f}")
        return float(latest_vix)
    except Exception as e:
        logging.error(f"Erreur lors de la recuperation du VIX : {e}")
        # Fallback : on renvoie une moyenne historique si l'API echoue
        return 20.0

if __name__ == "__main__":
    print(get_latest_vix())
