import numpy as np
import matplotlib.pyplot as plt

from arc.models.ridge_regression import RidgeRegression


X = np.array([
    [1, 2],
    [2, 1],
    [3, 5],
    [4, 2],
    [5, 4]
], dtype=float)

# True relationship:
# y = 2*x1 + 3*x2 + 1
y = 2 * X[:, 0] + 3 * X[:, 1] + 1


model = RidgeRegression()

model.fit(
    X,
    y,
    learning_rate=0.01,
    epochs=5000,
    alpha=0.1
)

print("Weights:", model.weights)
print("Bias:", model.bias)
print("Final loss:", model.loss_history[-1])

new_sample = np.array([[6, 3]], dtype=float)

prediction = model.predict(new_sample)

print("Prediction:", prediction)
print("Expected:", 22)


plt.plot(model.loss_history)
plt.xlabel("Epoch")
plt.ylabel("Ridge Loss")
plt.title("Ridge Regression Training")
plt.grid(True)

plt.show()