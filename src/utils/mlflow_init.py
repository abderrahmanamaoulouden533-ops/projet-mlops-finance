"""Initialisation locale de MLflow (backend SQLite, recommandé depuis MLflow 3.13)."""
import mlflow

EXPERIMENT_NAME = "finance-risk-forecast"
TRACKING_URI = "sqlite:///mlflow.db"   # fichier local, aucun serveur requis

def init_mlflow() -> str:
    """Configure l'URI SQLite et l'expérience. Retourne l'ID d'expérience."""
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    exp = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    return exp.experiment_id