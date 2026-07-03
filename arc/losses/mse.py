import numpy as np

class MeanSquaredError:
    
    def calculate(self,y_true,y_pred):
        total_error = 0
        if len(y_true) != len(y_pred):
            raise ValueError("y_true and y_pred must have the same length.")
        for i in range(len(y_true)):
            error = y_true[i]-y_pred[i]
            squared_error = error**2
            total_error+=squared_error
        
        return total_error/(len(y_true))