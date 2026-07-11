import numpy as np


class LogLossError:

    def calculate(self, y_true, y_pred):

        if len(y_true) != len(y_pred):
            raise ValueError("y_true and y_pred must have the same length.")

        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)

        loss = -np.mean(
            y_true * np.log(y_pred) +
            (1 - y_true) * np.log(1 - y_pred)
        )

        return loss