import mlflow
from mlflow.tracking import MlflowClient
import logging
import shutil
import os

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()

def promote_best_model():
    exp = client.get_experiment_by_name("finance-risk-forecast")
    if not exp:
        raise ValueError("Experience introuvable.")

    logging.info("Recherche du meilleur run...")
    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=["metrics.mean_rmse ASC"],
        max_results=1
    )
    
    if not runs:
        raise ValueError("Aucun run trouve.")
        
    best_run = runs[0]
    best_run_id = best_run.info.run_id
    best_rmse = best_run.data.metrics["mean_rmse"]
    
    logging.info(f"Meilleur run trouve: {best_run_id} avec RMSE={best_rmse:.4f}")
    
    model_name = "VolatilityForecaster"
    model_uri = f"runs:/{best_run_id}/model"
    
    logging.info(f"Enregistrement du modele sous le nom '{model_name}'...")
    model_version = mlflow.register_model(model_uri, model_name)
    version_number = model_version.version
    
    logging.info(f"Attribution de l'alias 'champion' a la version {version_number}...")
    client.set_registered_model_alias(
        name=model_name,
        alias="champion",
        version=version_number
    )
    
    # NOUVEAU : Export local pour le conteneur Docker
    logging.info("Exportation du modele champion dans models/champion/...")
    if os.path.exists("models/champion"):
        shutil.rmtree("models/champion")
    
    mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{model_name}@champion",
        dst_path="models/champion"
    )
    
    logging.info("Modele promu et exporte avec succes !")

if __name__ == "__main__":
    promote_best_model()
