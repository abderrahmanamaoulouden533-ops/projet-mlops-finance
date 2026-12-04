"""Verifie que MLflow trace bien un run dans l'experience attendue."""
from src.utils.mlflow_init import init_mlflow, EXPERIMENT_NAME, TRACKING_URI
import mlflow

def main() -> None:
    exp_id = init_mlflow()
    print(f"Experiment '{EXPERIMENT_NAME}' -> id={exp_id} (backend: {TRACKING_URI})")
    with mlflow.start_run(run_name="smoke-test"):
        mlflow.log_param("purpose", "smoke-test")
        mlflow.log_metric("dummy", 0.0)
    print("Run enregistre. Verifier avec: mlflow ui --backend-store-uri sqlite:///mlflow.db")

if __name__ == "__main__":
    main()
