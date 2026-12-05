import bentoml

import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("iris")
MODEL_NAME = "iris-classifier"

mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion")

bento_model = bentoml.mlflow.import_model(
    "iris-classifier",                                  # name in BentoML's store
    model_uri=f"models:/{MODEL_NAME}@champion",
    signatures={"predict": {"batchable": True}},
    labels={"mlflow_model": MODEL_NAME, "mlflow_version": str(mv.version)},
)
print(f"imported @champion (MLflow v{mv.version}) as {bento_model.tag}")