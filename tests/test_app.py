from app.predict import predict


def test_prediction_returns_valid_species():
    # sepal length, sepal width, petal length, petal width (cm)
    features = [5.1, 3.5, 1.4, 0.2]
    result = predict(features)
    # predict() returns the species name
    assert isinstance(result, str)
    assert result in {"setosa", "versicolor", "virginica"}
