import bentoml
import pandas as pd
from pydantic import BaseModel, Field

FEATURES = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]


class IrisFeatures(BaseModel):
    SepalLengthCm: float = Field(gt=0, le=20, examples=[5.1])
    SepalWidthCm: float = Field(gt=0, le=20, examples=[3.5])
    PetalLengthCm: float = Field(gt=0, le=20, examples=[1.4])
    PetalWidthCm: float = Field(gt=0, le=20, examples=[0.2])


class Prediction(BaseModel):
    species: str
    model_version: str


class BatchPrediction(BaseModel):
    predictions: list[Prediction]
    count: int


@bentoml.service(resources={"cpu": "1"}, traffic={"timeout": 10})
class IrisService:
    # latest imported champion in BentoML's model store
    model_ref = bentoml.models.BentoModel("iris-classifier:latest")

    def __init__(self):
        self.model = bentoml.mlflow.load_model(self.model_ref)
        self.version = self.model_ref.info.labels.get("mlflow_version", "unknown")

    def _predict(self, rows: list[IrisFeatures]) -> list[Prediction]:
        df = pd.DataFrame([r.model_dump() for r in rows], columns=FEATURES)
        preds = self.model.predict(df)
        return [Prediction(species=str(p), model_version=self.version) for p in preds]

    @bentoml.api
    def predict(self, features: IrisFeatures) -> Prediction:
        return self._predict([features])[0]

    @bentoml.api
    def predict_batch(self, items: list[IrisFeatures]) -> BatchPrediction:
        preds = self._predict(items)
        return BatchPrediction(predictions=preds, count=len(preds))

    @bentoml.api(route="/model_info")
    def model_info(self) -> dict:
        return {"model": "iris-classifier", "mlflow_version": self.version,
                "bento_tag": str(self.model_ref.tag)}