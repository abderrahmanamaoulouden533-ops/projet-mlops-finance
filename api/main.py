import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
from api.schemas import ModelInput
import logging

mlflow.set_tracking_uri("sqlite:///mlflow.db")
MODEL_URI = "models:/VolatilityForecaster@champion"
model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Code execute au demarrage
    global model
    logging.info(f"Chargement du modele depuis {MODEL_URI}...")
    try:
        model = mlflow.sklearn.load_model(MODEL_URI)
        logging.info("Modele charge avec succes.")
    except Exception as e:
        logging.error(f"Erreur lors du chargement du modele: {e}")
    yield
    # Code execute a l'arret (optionnel)
    model = None

app = FastAPI(title="API Volatilite Financiere", version="1.0.0", lifespan=lifespan)

@app.post("/predict")
def predict(data: ModelInput):
    if model is None:
        raise HTTPException(status_code=500, detail="Modele non charge")
    
    # L'ORDRE EXACT doit etre : GC=F, EURUSD=X, ^GSPC, BTC-USD, CL=F
    input_df = pd.DataFrame([{
        "GC=F_log_return": data.gold,
        "EURUSD=X_log_return": data.eurusd,
        "^GSPC_log_return": data.gspc,
        "BTC-USD_log_return": data.btc,
        "CL=F_log_return": data.oil
    }])
    
    try:
        prediction = model.predict(input_df)[0]
        return {"predicted_volatility": float(prediction)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}
