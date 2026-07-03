from arc.losses.mse import MeanSquaredError


def test_mse():
    mse = MeanSquaredError()

    y_true = [10, 20, 30]
    y_pred = [12, 18, 29]

    result = mse.calculate(y_true, y_pred)

    assert result == 3