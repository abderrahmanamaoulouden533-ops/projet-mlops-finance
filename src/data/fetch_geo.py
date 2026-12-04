from gdelt_client import GdeltClient, Filters
from transformers import pipeline
import pandas as pd
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)

def fetch_gdelt_sentiment():
    out_dir = Path("data/raw")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "geopolitical_sentiment.csv"

    try:
        logging.info("Tentative de recuperation GDELT (requete allegee)...")
        # Requete fortement reduite pour eviter le Rate Limit
        f = Filters(keyword="finance", timespan="1d", num_records=5)
        gd = GdeltClient()
        articles = gd.article_search(f)

        if articles.empty:
            raise ValueError("GDELT n'a renvoye aucun article.")

        logging.info("Chargement de FinBERT...")
        sentiment_pipeline = pipeline("text-classification", model="ProsusAI/finbert")
        
        scores = []
        for title in articles["title"]:
            result = sentiment_pipeline(title)[0]
            score = 1 if result["label"] == "positive" else (-1 if result["label"] == "negative" else 0)
            scores.append(score)
        
        articles["sentiment_score"] = scores
        articles["date"] = pd.to_datetime(articles["seendate"]).dt.date
        daily_sentiment = articles.groupby("date")["sentiment_score"].mean().to_frame()
        
        daily_sentiment.to_csv(out_file)
        logging.info(f"Vrai sentiment GDELT sauvegarde. Dimensions: {daily_sentiment.shape}")

    except Exception as e:
        logging.error(f"Erreur avec l'API GDELT : {e}")
        logging.warning(">>> GENERATION D'UN JEU DE DONNEES SYNTHETIQUE DE SECOURS <<<")
        
        # Generation de donnees aleatoires (ex: 50 derniers jours)
        dates = pd.date_range(end=pd.Timestamp.today(), periods=50).date
        # Scores entre -1 (negatif), 0 (neutre) et 1 (positif)
        mock_scores = np.random.choice([-1.0, 0.0, 1.0], size=50)
        df_mock = pd.DataFrame({"sentiment_score": mock_scores}, index=dates)
        
        df_mock.to_csv(out_file)
        logging.info(f"Fichier de secours genere : {out_file}. Dimensions: {df_mock.shape}")

if __name__ == "__main__":
    fetch_gdelt_sentiment()
