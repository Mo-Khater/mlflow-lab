from mlflow_lab.train import get_candidates, load_data

SPECIES = {"Iris-setosa", "Iris-versicolor", "Iris-virginica"}
FEATURES = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]


def test_load_data():
    X_train, X_test, y_train, _ = load_data()
    assert list(X_train.columns) == FEATURES
    assert len(X_train) + len(X_test) == 150
    assert set(y_train) == SPECIES


def test_every_candidate_trains_and_is_decent():
    X_train, X_test, y_train, y_test = load_data()
    for name, model in get_candidates().items():
        model.fit(X_train, y_train)
        assert model.score(X_test, y_test) > 0.80, f"{name} is too weak"