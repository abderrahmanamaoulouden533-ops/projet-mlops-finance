"""
Validation du dataset des features avec Pandera.
Échoue (exit 1) si le schéma n'est pas respecté.
"""
import sys
import logging
from pathlib import Path
import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Column, Check, DataFrameSchema

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

FEATURES_PATH = Path("data/processed/features.csv")

# --- Définition du schéma strict ---
schema = DataFrameSchema(
    columns={
        "Date": Column(pa.DateTime, unique=True, checks=Check(lambda s: s.is_monotonic_increasing)),
        "^GSPC_realized_vol": Column(float, Check.ge(0), nullable=False),
        "^GSPC_log_return": Column(float, nullable=False),
        "VIX": Column(float, Check.gt(0), nullable=False),
        "10Y_Treasury": Column(float, nullable=True),  # peut avoir des trous
        # Les autres colonnes sont vérifiées dynamiquement par type
    },
    checks=[
        Check(lambda df: len(df) > 1000, error="Le dataset est trop petit (< 1000 lignes)"),
        Check(lambda df: df["Date"].min().year >= 2015, error="Les données commencent trop tôt (avant 2015)"),
    ],
    strict=False,  # autorise d'autres colonnes (log_returns, etc.)
    coerce=True,   # convertit les types si nécessaire
)

def validate():
    if not FEATURES_PATH.exists():
        logging.error(f"Fichier introuvable : {FEATURES_PATH}")
        sys.exit(1)
        
    logging.info(f"Chargement de {FEATURES_PATH}...")
    df = pd.read_csv(FEATURES_PATH, parse_dates=["Date"])
    
    try:
        schema.validate(df, lazy=True)
        logging.info("✅ Validation Pandera réussie : le dataset est sain.")
    except pa.errors.SchemaErrors as e:
        logging.error("❌ Validation échouée : le dataset ne respecte pas le schéma.")
        logging.error(e.failure_cases)
        sys.exit(1)

if __name__ == "__main__":
    validate()