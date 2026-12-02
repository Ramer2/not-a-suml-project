from app.predict import predict


def test_prediction_returns_valid_species():
    features = [5.1, 3.5, 1.4, 0.2]  # sepal length, sepal width, petal length, petal width (cm)
    result = predict(features)
    # predict() returns the species name (Task 2 contract), not the class ID 0/1/2
    assert isinstance(result, str)
    assert result in {"setosa", "versicolor", "virginica"}
