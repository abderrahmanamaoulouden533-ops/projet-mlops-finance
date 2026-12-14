import pandas as pd
import pandera.pandas as pa
from pandera import Column, Check
import logging, json
from pathlib import Path
from datetime import datetime

logging.basicConfig(level=logging.INFO)

def validate_features():
    logging.info("Validation Pandera de features.csv...")
    schema = pa.DataFrameSchema({
        "^GSPC_realized_vol": Column(float, Check.ge(0), required=True),
        "VIX": Column(float, Check.in_range(5, 100), required=True),
    }, strict=False)

    df = pd.read_csv("data/processed/features.csv")
    schema.validate(df)

    out = Path("data/processed/validation_ok.txt")
    out.write_text(json.dumps({
        "status": "ok",
        "rows": len(df),
        "columns": list(df.columns),
        "timestamp": datetime.now().isoformat()
    }, indent=2), encoding="utf-8")
    logging.info("Validation OK. Fichier validation_ok.txt genere.")
    return True

# Alias de compatibilite pour tests/test_data_quality.py
def validate():
    return validate_features()

if __name__ == "__main__":
    validate_features()

