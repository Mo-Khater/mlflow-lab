from airflow.sdk import dag, task

MODEL_NAME = "iris-classifier"
SERVING_DIR = "/opt/airflow/project/serving"   # where service.py + bentofile.yaml live
RELEASES_DIR = "/opt/airflow/project/releases"

@dag(schedule=None, catchup=False, tags=["mlops"])
def iris_training():

    @task
    def train_candidates() -> dict:
        import mlflow

        from mlflow_lab.train import get_candidates, load_data, train_one

        mlflow.set_experiment("iris")
        X_train, X_test, y_train, y_test = load_data()
        with mlflow.start_run(run_name="airflow-model-comparison"):
            results = [train_one(name, model, X_train, X_test, y_train, y_test)
                       for name, model in get_candidates().items()]
        best = max(results, key=lambda r: r["score"])
        best["score"] = float(best["score"])
        return best

    @task
    def register_and_promote(best: dict) -> dict:
        from mlflow_lab.train import register_and_maybe_promote

        return register_and_maybe_promote(best)

    @task.short_circuit
    def check_promoted(result: dict) -> bool:
        if not result["promoted"]:
            print(f"v{result['version']} did not beat the champion -> skipping release")
        return result["promoted"]

    @task
    def import_champion(result: dict) -> str:
        import bentoml

        bento_model = bentoml.mlflow.import_model(
            MODEL_NAME,
            model_uri=f"models:/{MODEL_NAME}@champion",
            signatures={"predict": {"batchable": True}},
            labels={"mlflow_model": MODEL_NAME, "mlflow_version": str(result["version"])},
        )
        return str(bento_model.tag)

    @task
    def build_bento(model_tag: str, result: dict) -> str:
        import bentoml

        bento = bentoml.bentos.build_bentofile(
            f"{SERVING_DIR}/bentofile.yaml",
            build_ctx=SERVING_DIR,
            labels={"mlflow_version": str(result["version"]), "model_tag": model_tag},
        )
        print(f"built {bento.tag} with model {model_tag}")
        return str(bento.tag)

    @task
    def export_bento(bento_tag: str, result: dict) -> str:
        import bentoml

        path = f"{RELEASES_DIR}/iris_service-v{result['version']}.bento"
        bentoml.bentos.export_bento(bento_tag, path)   # Bento + model in one file
        print(f"exported {bento_tag} -> {path}")
        return path

    result = register_and_promote(train_candidates())
    model_tag = import_champion(result)
    check_promoted(result) >> model_tag
    bento_tag = build_bento(model_tag, result)
    export_bento(bento_tag, result)


iris_training()