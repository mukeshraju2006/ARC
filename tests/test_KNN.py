import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from arc.models.knn import KNeighboursClassifier

# ==========================
# Training Data
# ==========================
X_train = np.array([
    [1, 2],
    [2, 3],
    [3, 3],
    [6, 5],
    [7, 7],
    [8, 6]
])

y_train = np.array([0, 0, 0, 1, 1, 1])

# ==========================
# Create Model
# ==========================
model = KNeighboursClassifier(k=3)

# Train
model.fit(X_train, y_train)

# ==========================
# Test Data
# ==========================
X_test = np.array([
    [2, 2],
    [7, 6],
    [4, 4]
])

# Predict
predictions = model.predict(X_test)

print("Predictions:", predictions)

# ==========================
# Plot Training Data
# ==========================
plt.figure(figsize=(8,6))

# Plot Class 0
plt.scatter(
    X_train[y_train == 0][:,0],
    X_train[y_train == 0][:,1],
    color="blue",
    s=100,
    label="Class 0"
)

# Plot Class 1
plt.scatter(
    X_train[y_train == 1][:,0],
    X_train[y_train == 1][:,1],
    color="red",
    s=100,
    label="Class 1"
)

# Plot Test Points
plt.scatter(
    X_test[:,0],
    X_test[:,1],
    color="green",
    marker="*",
    s=250,
    label="Test Points"
)

# Annotate Predictions
for point, pred in zip(X_test, predictions):
    plt.text(
        point[0] + 0.1,
        point[1] + 0.1,
        f"Pred={pred}",
        fontsize=10
    )

plt.title("K-Nearest Neighbors Classification")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.grid(True)
plt.legend()

plt.show()

from sklearn.neighbors import KNeighborsClassifier

sk_model = KNeighborsClassifier(n_neighbors=3)

sk_model.fit(X_train, y_train)

sk_predictions = sk_model.predict(X_test)

print("Scikit-Learn Predictions:", sk_predictions)

print("ARC Predictions        :", predictions)

print("Match:", np.array_equal(predictions, sk_predictions))