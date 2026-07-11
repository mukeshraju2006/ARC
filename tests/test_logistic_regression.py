import numpy as np
from arc.models.logistic_regression import LogisticRegression
import matplotlib.pyplot as plt

X = np.array([
    [1],
    [2],
    [3],
    [4],
    [5],
    [6]
])

y = np.array([0, 0, 0, 1, 1, 1])

model = LogisticRegression()
model.fit(X, y, learning_rate=1, epochs=1000)

print("Weights:", model.weights)
print("Bias:", model.bias)
print("Probabilities:", model.predict_proba(X))
print("Predictions:", model.predict(X))
print("Final Loss:", model.loss_history[-1])

plt.figure(figsize=(8, 5))
plt.plot(model.loss_history)
plt.title("Logistic Regression Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Log Loss")
plt.grid(True)
plt.show()