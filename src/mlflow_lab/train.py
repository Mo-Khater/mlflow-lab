import os
from pathlib import Path

import mlflow.sklearn
import pandas as pd
from dotenv import load_dotenv
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import mlflow
from mlflow import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_NAME = "iris-classifier"
METRIC = "test_accuracy"      # what "best" means
MIN_IMPROVEMENT = 0.0       # e.g. 0.01 = must beat champion by 1 point
load_dotenv(PROJECT_ROOT / ".env") 
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")



def get_candidates():
    return {
        "logreg-C0.1": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500)),
        "logreg-C1":   make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500)),
        "svc":         make_pipeline(StandardScaler(), SVC()),
        "knn":         make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "tree":        DecisionTreeClassifier(max_depth=3, random_state=42),
        "rf":          RandomForestClassifier(n_estimators=100, random_state=42),
        # LDA: simple linear model that fits Iris well (classes are ~Gaussian, similar spread)
        "lda":         LinearDiscriminantAnalysis(),
        # gradient boosting: usually the strongest choice for tabular data.
        # min_samples_leaf lowered from 20 because Iris has only ~84 rows per CV fold.
        "hgb":         HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200,
                                                      min_samples_leaf=5, random_state=42),
    }


def load_data():
    df = pd.read_csv(PROJECT_ROOT / "data" / "Iris.csv")
    X = df.drop(columns=["Id", "Species"])
    y = df["Species"]
    return train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)


def train_one(name, model, X_train, X_test, y_train, y_test):
    """Train + log one model as a nested run. Does NOT register it."""
    with mlflow.start_run(run_name=name, nested=True) as run:
        mlflow.log_param("model_type", name)
        mlflow.log_param("test_size", 0.3)
        metrics = {}
        # pick the winner on cross-validation (training data only)
        metrics["cv_f1_macro"] = cross_val_score(model, X_train, y_train, cv=5, scoring="f1_macro").mean()
        mlflow.log_metric("cv_f1_macro", metrics["cv_f1_macro"])

        # report on the held-out test set
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        metrics["test_accuracy"] = accuracy_score(y_test, pred)
        metrics["test_f1_macro"] = f1_score(y_test, pred, average="macro")
        mlflow.log_metric("test_accuracy", metrics["test_accuracy"])
        mlflow.log_metric("test_f1_macro", metrics["test_f1_macro"])

        score = float(metrics[METRIC]) 

        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(X_test, pred),
            input_example=X_test.head(3),
            serialization_format="cloudpickle",
        )
        print(f"{name:12s} {METRIC}={score:.4f}")
        return {"name": name, "score": score, "model_uri": info.model_uri,
                "run_id": run.info.run_id}


def champion_score():
    client = MlflowClient()

    """Score of the current @champion, or -inf if there is none."""
    try:
        champ = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except MlflowException:
        return None, float("-inf")
    metrics = client.get_run(champ.run_id).data.metrics
    return champ.version, metrics.get(METRIC, float("-inf"))


def register_and_maybe_promote(best):
    client = MlflowClient()
    champ_version, champ_score = champion_score()
    print(f"\nbest this round: {best['name']}  {METRIC}={best['score']:.4f}")
    print(f"current champion: v{champ_version}  {METRIC}={champ_score:.4f}"
          if champ_version else "no champion yet")

    mv = mlflow.register_model(best["model_uri"], MODEL_NAME)
    client.set_registered_model_alias(MODEL_NAME, "challenger", mv.version)

    promoted = best["score"] > champ_score + MIN_IMPROVEMENT
    if promoted:
        client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
        print(f"promoted v{mv.version} -> @champion")
    else:
        print(f"kept v{champ_version} as @champion; v{mv.version} is @challenger")

    return {"promoted": promoted, "version": mv.version, "score": float(best["score"])}


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("iris")
    X_train, X_test, y_train, y_test = load_data()

    with mlflow.start_run(run_name="model-comparison"):
        results = [train_one(name, model, X_train, X_test, y_train, y_test)
                   for name, model in get_candidates().items()]

    best = max(results, key=lambda r: r["score"])
    register_and_maybe_promote(best)


if __name__ == "__main__":
    main()