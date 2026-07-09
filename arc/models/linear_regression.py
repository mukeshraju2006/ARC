from arc.losses.mse import MeanSquaredError
import numpy as np
class LinearRegression:

    def __init__(self):
        self.weight = 0.0
        self.bias = 0.0
        self.loss_history=[]

    def predict(self,X):
        return self.weight * X + self.bias
    
    def fit(self,X,y,learning_rate,epochs):
        mse=MeanSquaredError()
        for _ in range(epochs):
            y_pred= self.predict(X)
            loss=mse.calculate(y,y_pred)
            new_weight=self.weight-(learning_rate*((np.sum((y_pred-y)*X))/len(y))*2)
            new_bias=self.bias-(learning_rate*((np.sum(y_pred-y))/len(y))*2)
            self.weight=new_weight
            self.bias=new_bias
            self.loss_history.append(loss)
