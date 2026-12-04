import os
import logging
import time

import mlflow
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.security import APIKeyHeader
from contextlib import asynccontextmanager
from api.schemas import ModelInput, AllocationInput
from pypfopt import EfficientFrontier, risk_models, expected_returns

load_dotenv()

MODEL_PATH = "models/champion"
model = None
API_KEY_NAME = "X-API-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=True)
_DEFAULT_KEY = "secret-key-etudiant-emsi"
VALID_API_KEYS = {os.environ.get("d7050558fc8b5516f5587b2839833b36", _DEFAULT_KEY)}
async def verify_api_key(api_key: str = Depends(api_key_header)):
    if api_key not in VALID_API_KEYS:
        raise HTTPException(status_code=403, detail="Cle API invalide")
    return api_key

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    logging.info(f"Chargement du modele depuis {MODEL_PATH}...")
    try:
        model = mlflow.sklearn.load_model(MODEL_PATH)
        logging.info("Modele charge avec succes.")
    except Exception as e:
        logging.error(f"Erreur lors du chargement du modele: {e}")
    yield
    model = None

app = FastAPI(title="API Volatilite Financiere", version="4.0.0", lifespan=lifespan)

@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    response.headers["X-Process-Time"] = str(time.time() - start_time)
    return response

@app.post("/predict")
def predict(data: ModelInput, api_key: str = Depends(verify_api_key)):
    if model is None:
        raise HTTPException(status_code=500, detail="Modele non charge")
    
    input_df = pd.DataFrame([{
        "BTC-USD_log_return": data.btc,
        "CL=F_log_return": data.oil,
        "ETH-USD_log_return": data.eth,
        "EURUSD=X_log_return": data.eurusd,
        "GC=F_log_return": data.gold,
        "MASI_log_return": data.masi,
        "USDJPY=X_log_return": data.usdjpy,
        "^FCHI_log_return": data.fchi,
        "^GSPC_log_return": data.gspc,
        "10Y_Treasury": data.treasury,
        "VIX": data.vix,
        "sentiment_score": data.sentiment
    }])
    
    # On garde l'ordre exact de l'entrainement
    input_df = input_df[model.feature_names_in_]
    
    try:
        prediction = model.predict(input_df)[0]
        return {"predicted_volatility": float(prediction)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/allocate")
def allocate(data: AllocationInput, api_key: str = Depends(verify_api_key)):
    try:
        df = pd.read_csv("data/raw/market_prices_global.csv", header=[0, 1], index_col=0, parse_dates=True)
        prices = df["Close"].ffill().dropna()
        mu = expected_returns.mean_historical_return(prices)
        S = risk_models.sample_cov(prices)
        
        ef = EfficientFrontier(mu, S)
        if data.risk_profile == "conservative": ef.min_volatility()
        else: ef.max_sharpe()
            
        weights = ef.clean_weights()
        performance = ef.portfolio_performance(verbose=False)
        allocation_usd = {k: round(v * data.budget, 2) for k, v in weights.items() if v > 0.01}
        
        return {
            "profile": data.risk_profile, "budget": data.budget,
            "weights": {k: round(v*100, 2) for k, v in weights.items() if v > 0.01},
            "allocation_usd": allocation_usd,
            "expected_annual_return": round(performance[0]*100, 2),
            "annual_volatility": round(performance[1]*100, 2),
            "sharpe_ratio": round(performance[2], 2)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/health")
def health(): return {"status": "ok", "model_loaded": model is not None}

@app.get("/model-info")
def model_info(): return {"model_name": "VolatilityForecaster", "alias": "champion", "status": "production", "version": "v4_all_markets"}
