"""Récupère les dernières news financières via des flux RSS (Yahoo Finance, CNBC)."""
import logging
from datetime import datetime
import requests
import feedparser

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Liste de flux RSS de secours
RSS_FEEDS = [
    ("Yahoo Finance", "https://finance.yahoo.com/news/rssindex"),
    ("CNBC", "https://www.cnbc.com/id/100003114/device/rss/rss.html"),
]

# En-tête pour simuler un vrai navigateur (évite le blocage 403)
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

def get_latest_news(limit: int = 5) -> list[dict]:
    for source_name, url in RSS_FEEDS:
        try:
            logging.info(f"Tentative de récupération depuis {source_name}...")
            response = requests.get(url, headers=HEADERS, timeout=10)
            response.raise_for_status()
            
            feed = feedparser.parse(response.content)
            if not feed.entries:
                logging.warning(f"Aucune entrée trouvée pour {source_name}.")
                continue
                
            news = []
            for entry in feed.entries[:limit]:
                news.append({
                    "title": entry.title,
                    "link": entry.link,
                    "published": entry.get("published", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                    "source": source_name
                })
            logging.info(f"✅ {len(news)} news récupérées depuis {source_name}.")
            return news
        except Exception as e:
            logging.error(f"Erreur avec {source_name} : {e}")
            
    logging.error("❌ Impossible de récupérer les news depuis toutes les sources.")
    return []

if __name__ == "__main__":
    for n in get_latest_news(3):
        print(f"[{n['source']}] {n['title']}")