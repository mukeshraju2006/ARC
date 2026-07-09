import numpy as np
from arc.models.linear_regression import LinearRegression
import matplotlib.pyplot as plt
X = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([3, 5, 7, 9, 11], dtype=float)

model = LinearRegression()

model.fit(
    X,
    y,
    learning_rate=0.01,
    epochs=1000
)

print("Weight:", model.weight)
print("Bias:", model.bias)
print("Final loss:", model.loss_history[-1])
print("Prediction for 6:", model.predict(6))

plt.plot(model.loss_history)
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Training Loss")
plt.show()
print(model.loss_history[-10:])