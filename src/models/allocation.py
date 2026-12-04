import pandas as pd
from pypfopt import EfficientFrontier, risk_models, expected_returns
import logging

logging.basicConfig(level=logging.INFO)

def suggest_allocation(risk_profile="moderate"):
    # Chargement des prix (on utilise les donnees brutes pour les rendements)
    df = pd.read_csv("data/raw/market_prices.csv", header=[0, 1], index_col=0, parse_dates=True)
    prices = df["Close"].ffill()
    
    # Calcul des rendements et de la covariance
    mu = expected_returns.mean_historical_return(prices)
    S = risk_models.sample_cov(prices)
    
    # Optimisation selon le profil
    ef = EfficientFrontier(mu, S)
    if risk_profile == "conservative":
        ef.min_volatility()
    elif risk_profile == "aggressive":
        ef.max_sharpe()
    else:  # moderate
        ef.max_sharpe()
    
    weights = ef.clean_weights()
    logging.info(f"Allocation suggeree pour profil {risk_profile}: {weights}")
    return weights

if __name__ == "__main__":
    suggest_allocation("moderate")
