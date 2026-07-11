import numpy as np

from arc.losses.log_loss import LogLossError


class LogisticRegression:

    def __init__(self):
        self.weights = None
        self.bias = 0
        self.loss_history = []

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def predict_proba(self, X):
        z = X @ self.weights + self.bias
        return self.sigmoid(z)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return (probabilities >= 0.5).astype(int)
    
    def fit(self, X, y, learning_rate=0.01, epochs=1000):
        n_samples, n_features = X.shape

        # Initialize parameters
        self.weights = np.zeros(n_features)
        self.bias = 0

        loss_fn = LogLossError()

        for _ in range(epochs):

            # Linear output
            z = X @ self.weights + self.bias

            # Apply sigmoid
            y_pred = self.sigmoid(z)

            # Compute loss
            loss = loss_fn.calculate(y, y_pred)
            self.loss_history.append(loss)

            # Compute gradients
            dw = (X.T @ (y_pred - y)) / n_samples
            db = np.mean(y_pred - y)

            # Update parameters
            self.weights -= learning_rate * dw
            self.bias -= learning_rate * db