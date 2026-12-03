"""Vérifie que MLflow trace bien un run dans l'expérience attendue."""
from src.utils.mlflow_init import init_mlflow, EXPERIMENT_NAME
import mlflow

def main() -> None:
    exp_id = init_mlflow()
    print(f"Experiment '{EXPERIMENT_NAME}' -> id={exp_id}")
    with mlflow.start_run(run_name="smoke-test"):
        mlflow.log_param("purpose", "smoke-test")
        mlflow.log_metric("dummy", 0.0)
    print("Run enregistre. Verifier avec: mlflow ui --backend-store-uri file:./mlruns")

if __name__ == "__main__":
    main()
