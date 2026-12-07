from airflow.sdk import dag, task


@dag(schedule=None, catchup=False, tags=["lesson"])
def hello_mlops():
    @task
    def check_imports() -> dict:
        import bentoml
        import mlflow
        import sklearn

        return {"mlflow": mlflow.__version__, "sklearn": sklearn.__version__,
                "bentoml": bentoml.__version__}

    @task
    def show(versions: dict):
        print("versions inside Airflow:", versions)

    show(check_imports())


hello_mlops()