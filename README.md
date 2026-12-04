# Plateforme éducative d'aide à la décision en risque de marché

**Module :** Déploiement d'applications intelligentes (MLOps)  
**École :** EMSI — 5e année IA & Data  
**Nature :** outil éducatif — **ne constitue pas un conseil en investissement**

---

## En une phrase

Prévoir la **volatilité réalisée** du S&P 500 à J+1 (et non la direction des prix), avec une chaîne MLOps complète : données versionnées (DVC), expériences tracées (MLflow), modèle promu par alias, API sécurisée, interface Streamlit, conteneurisation Docker, surveillance de la dérive.

## Résultats (holdout temporel strict, 80/20, sans leakage)

| Modèle | RMSE holdout | Type |
|---|---|---|
| **HAR-X (HAR + VIX)** — *champion @champion* | **0.0122** | ML (OLS 4 features) |
| Persistence (`RV[t]` prédit `RV[t+1]`) | 0.0130 | Baseline naïve |
| GARCH(1,1) annualisé | 0.0278 | Statistique |
| Constante (moyenne train) | 0.0758 | Baseline naïve |
| FLAML AutoML (`extra_tree`) | 0.0167 | ML (AutoML) |

Interprétation honnête : la cible est **hautement persistante** (RV21 avec 20 jours de recouvrement), donc la persistence est une baseline très forte. HAR-X la bat de **6 %** — gain modeste mais statistiquement réel, conforme à la littérature (Corsi 2009, Byeongchan 2019).

## Architecture

```text
yfinance / FRED ─┐
casased (MASI)  ─┼──► src/data/       (collecte, fusion, fallback)
GDELT (abandonné)┘         │
                          ▼
                   src/features/build_features.py  (RV21, lags HAR, VIX)
                          │
                          ▼
              data/processed/features.csv  ──── DVC versionné
                          │
                          ▼
              src/models/ (compare_automl, train_champion)
                          │
                          ▼
              MLflow Registry  @champion  (sqlite:///mlflow.db)
                          │
                          ▼
        models/champion/  (HAR-X exporté, feature_schema.json)
                          │
                          ▼
        api/main.py (FastAPI)  ◄─── X-API-Key ───►  app/streamlit_app.py
                          │
                          ▼
        Docker Compose / Hugging Face Spaces