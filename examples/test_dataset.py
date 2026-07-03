import pandas as pd

from arc.data.dataset import Dataset


df = pd.DataFrame(
    {
        "Age": [21, 25, 30],
        "Salary": [25000, 40000, 55000],
        "Purchased": [0, 1, 1],
    }
)

dataset = Dataset(df, target="Purchased")

print(dataset.shape)
print(dataset.features)
print(dataset.target)