import json
from pathlib import Path

def test_champion_challenger_report_exists():
    """Le rapport champion/challenger doit exister et contenir une décision."""
    path = Path("metrics/champion_challenger.json")
    assert path.exists(), "Exécuter d'abord: python scripts/champion_challenger.py"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["decision"] in ("PROMOTED", "REJECTED")
    assert "rmse_champion" in data
    assert "rmse_challenger" in data

def test_challenger_worse_or_equal_to_champion():
    """Garde-fou : si le challenger est REJECTED, il ne doit pas battre le champion."""
    data = json.loads(Path("metrics/champion_challenger.json").read_text(encoding="utf-8"))
    if data["decision"] == "REJECTED":
        assert data["rmse_challenger"] >= data["rmse_champion"] - 1e-6, \
            "Un challenger REJECTED ne peut pas avoir un meilleur RMSE que le champion"