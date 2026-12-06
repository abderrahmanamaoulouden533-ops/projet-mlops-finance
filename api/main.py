import os
import logging
import time
from pathlib import Path
from openai import OpenAI


import mlflow
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.security import APIKeyHeader
from contextlib import asynccontextmanager
from api.schemas import ModelInput, AllocationInput, ChatInput
from pypfopt import EfficientFrontier, risk_models, expected_returns
from src.data.fetch_news import get_latest_news


load_dotenv()

# Configuration de l'assistant NVIDIA (Kimi K2.5)
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
if OPENROUTER_API_KEY:
        llm_client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
        default_headers={
            "HTTP-Referer": "https://projet-mlops-finance.streamlit.app",
            "X-Title": "Finance Risk Forecast"
        }
    )
else:
    llm_client = None
MODEL_PATH = "models/champion"
FEATURES_CSV = "data/processed/features.csv"
TARGET_COL = "^GSPC_realized_vol"
model = None
rv_cache = {"lag0": None, "lag5": None, "lag21": None}

API_KEY_NAME = "X-API-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=True)
_DEFAULT_KEY = "secret-key-etudiant-emsi"
VALID_API_KEYS = {os.environ.get("APP_API_KEY", _DEFAULT_KEY)}


async def verify_api_key(api_key: str = Depends(api_key_header)):
    if api_key not in VALID_API_KEYS:
        raise HTTPException(status_code=403, detail="Cle API invalide")
    return api_key


def _compute_rv_lags() -> None:
    """Charge la dernière ligne connue de features.csv et calcule RV_lag0/5/21."""
    df = pd.read_csv(FEATURES_CSV, index_col=0, parse_dates=True).sort_index()
    rv = df[TARGET_COL]
    rv_cache["lag0"] = float(rv.iloc[-1])
    rv_cache["lag5"] = float(rv.rolling(5).mean().iloc[-1])
    rv_cache["lag21"] = float(rv.rolling(21).mean().iloc[-1])
    logging.info(f"RV calculés : {rv_cache}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    logging.info(f"Chargement du modele depuis {MODEL_PATH}...")
    try:
        model = mlflow.sklearn.load_model(MODEL_PATH)
        logging.info(f"Modele charge. Features attendues : {list(model.feature_names_in_)}")
    except Exception as e:
        logging.error(f"Erreur lors du chargement du modele: {e}")
    try:
        _compute_rv_lags()
    except Exception as e:
        logging.error(f"Erreur calcul RV : {e}")
    yield
    model = None


app = FastAPI(title="API Volatilite Financiere", version="5.0.0", lifespan=lifespan)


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
    if rv_cache["lag5"] is None:
        raise HTTPException(status_code=503, detail="RV cache non initialise (features.csv)")

    rv_lag0 = data.rv_lag0 if data.rv_lag0 is not None else rv_cache["lag0"]
    row = {
        "RV_lag0": rv_lag0,
        "RV_lag5": rv_cache["lag5"],
        "RV_lag21": rv_cache["lag21"],
        "VIX": data.vix,
    }
    input_df = pd.DataFrame([row])
    input_df = input_df[list(model.feature_names_in_)]

    try:
        prediction = float(model.predict(input_df)[0])
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    return {
        "predicted_volatility": prediction,
        "predicted_volatility_pct": round(prediction * 100, 3),
        "inputs_used": {
            "RV_lag0": round(rv_lag0, 6),
            "RV_lag5": round(rv_cache["lag5"], 6),
            "RV_lag21": round(rv_cache["lag21"], 6),
            "VIX": data.vix,
        },
        "rv_lag0_source": "user_override" if data.rv_lag0 is not None else "auto_from_data",
    }


@app.post("/allocate")
def allocate(data: AllocationInput, api_key: str = Depends(verify_api_key)):
    try:
        df = pd.read_csv("data/raw/market_prices_global.csv", header=[0, 1], index_col=0, parse_dates=True)
        prices = df["Close"].ffill().dropna()
        mu = expected_returns.mean_historical_return(prices)
        S = risk_models.sample_cov(prices)

        ef = EfficientFrontier(mu, S)
        if data.risk_profile == "conservative":
            ef.min_volatility()
        else:
            ef.max_sharpe()

        weights = ef.clean_weights()
        performance = ef.portfolio_performance(verbose=False)
        allocation_usd = {k: round(v * data.budget, 2) for k, v in weights.items() if v > 0.01}

        return {
            "profile": data.risk_profile, "budget": data.budget,
            "weights": {k: round(v * 100, 2) for k, v in weights.items() if v > 0.01},
            "allocation_usd": allocation_usd,
            "expected_annual_return": round(performance[0] * 100, 2),
            "annual_volatility": round(performance[1] * 100, 2),
            "sharpe_ratio": round(performance[2], 2),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "rv_cache_ready": rv_cache["lag5"] is not None,
    }


@app.get("/model-info")
def model_info():
    info = {"model_name": "HAR_VIX_OLS", "alias": "champion", "version": "v5_har_x"}
    schema_path = Path(MODEL_PATH) / "feature_schema.json"
    if schema_path.exists():
        import json
        info["feature_schema"] = json.loads(schema_path.read_text(encoding="utf-8"))
    return info

@app.get("/calendar")
def get_calendar(limit: int = 5):
    try:
        df = pd.read_csv("data/raw/economic_calendar.csv")
        df["date"] = pd.to_datetime(df["date"])
        df = df[df["date"] >= pd.Timestamp.today().normalize()].sort_values("date")
        return df.head(limit).to_dict(orient="records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur calendrier : {e}")

@app.get("/news")
def get_news(limit: int = 5):
    try:
        from src.data.fetch_news import get_latest_news
        return get_latest_news(limit)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur news : {e}")

@app.post("/chat")
def chat(data: ChatInput, api_key: str = Depends(verify_api_key)):
    if not llm_client:
        raise HTTPException(status_code=503, detail="Clé NVIDIA manquante sur le serveur")

    try:
        # 1. Récupérer le contexte réel de l'application
        # On simule une prédiction avec le VIX actuel
        vix_actuel = 20.0
        pred_vol = model.predict(pd.DataFrame([{"RV_lag0": rv_cache["lag0"], "RV_lag5": rv_cache["lag5"], "RV_lag21": rv_cache["lag21"], "VIX": vix_actuel}]))[0] if model else 0.15
        
        # On récupère les 3 dernières news
        news = get_latest_news(limit=3)
        news_text = "\n".join([f"- {n['title']}" for n in news])
        
        # 2. Construire le prompt strict (Anti-Hallucination)
        prompt = f"""Tu es un assistant financier intégré à une plateforme éducative.
Tu dois répondre à la question de l'utilisateur en te basant UNIQUEMENT sur les données fournies ci-dessous.
Si la réponse n'est pas dans les données, dis poliment "Je n'ai pas cette information dans mes données actuelles."

--- CONTEXTE ACTUEL ---
Volatilité prévue S&P 500 à J+1 : {pred_vol*100:.2f}%
Niveau du VIX de référence : {vix_actuel}
Dernières actualités : 
{news_text}
-----------------------

Question de l'utilisateur : {data.message}
Réponse :"""

        # 3. Appeler le LLM NVIDIA
        response = llm_client.chat.completions.create(
            model="openrouter/free",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2, # Faible température pour éviter les inventions
            max_tokens=300
        )
        
        return {"response": response.choices[0].message.content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur assistant : {str(e)}")
@app.get("/debug-env")
def debug_env():
    key = os.environ.get("OPENROUTER_API_KEY", "")
    return {
        "exists": bool(key),
        "length": len(key),
        "prefix": key[:10] + "..." if key else "None",
        "has_spaces": key != key.strip() if key else False,
    }
