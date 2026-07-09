import pandas as pd

class Dataset:
    
    def __init__(self,data: pd.DataFrame, target: str):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame.")
        
        if target not in data.columns:
            raise ValueError(f"Target column '{target}' not found.")
        
        self.data = data 
        self.y = data[target].to_numpy()
        self.X = data.drop(columns=[target]).to_numpy

    @property
    def shape(self):
        return self.data.shape
