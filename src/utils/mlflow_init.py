"""Initialisation locale de MLflow (tracking file-based, pas de serveur requis)."""
import mlflow

EXPERIMENT_NAME = "finance-risk-forecast"

def init_mlflow() -> str:
    """Configure l'URI de tracking local et l'expérience. Retourne l'ID d'expérience."""
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment(EXPERIMENT_NAME)
    exp = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    return exp.experiment_id
