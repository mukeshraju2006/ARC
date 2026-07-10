import numpy as np
import matplotlib.pyplot as plt

from arc.models.multiple_linear_regression import MultipleLinearRegression


X = np.array([
    [1, 2],
    [2, 1],
    [3, 5],
    [4, 2],
    [5, 4]
], dtype=float)


# Hidden relationship:
# y = 2*x1 + 3*x2 + 1
y = 2 * X[:, 0] + 3 * X[:, 1] + 1


model = MultipleLinearRegression()

model.fit(
    X,
    y,
    learning_rate=0.01,
    epochs=5000
)


print("Weights:", model.weights)
print("Bias:", model.bias)
print("Final loss:", model.loss_history[-1])


new_sample = np.array([
    [6, 3]
], dtype=float)

prediction = model.predict(new_sample)

print("Prediction for [6, 3]:", prediction)
print("Expected prediction:", 2 * 6 + 3 * 3 + 1)


# Plot loss history
plt.plot(model.loss_history)

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Multiple Linear Regression Training Loss")

plt.show()