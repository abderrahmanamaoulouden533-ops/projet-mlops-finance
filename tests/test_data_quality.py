from src.data.validate_data import validate

def test_features_data_quality():
    """Si la validation plante, le test échoue."""
    validate()  # lève SystemExit(1) si corrompu