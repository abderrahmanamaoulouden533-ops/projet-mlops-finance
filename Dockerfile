FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV MLFLOW_ALLOW_FILE_STORE=true

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api/ ./api/
COPY app/ ./app/
COPY src/ ./src/
COPY models/champion/ ./models/champion/

# Données nécessaires pour l'API (allocation) et le calcul des RV (prédiction)
COPY data/raw/market_prices_global.csv ./data/raw/market_prices_global.csv
COPY data/raw/market_prices_maroc.csv ./data/raw/market_prices_maroc.csv
COPY data/processed/features.csv ./data/processed/features.csv
COPY data/raw/economic_calendar.csv ./data/raw/economic_calendar.csv

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]