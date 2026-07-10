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
        self.loss_history=[]
        mse=MeanSquaredError()
        if len(X) != len(y) or learning_rate < 0 or epochs < 0:
            raise ValueError("enter only valid inputs")
        for _ in range(epochs):
            y_pred= self.predict(X)
            loss=mse.calculate(y,y_pred)
            weight_gradient=((np.sum((y_pred-y)*X))/len(y))*2
            bias_gradient=((np.sum(y_pred-y))/len(y))*2
            new_weight=self.weight-(learning_rate*weight_gradient)
            new_bias=self.bias-(learning_rate*bias_gradient)
            self.weight=new_weight
            self.bias=new_bias
            self.loss_history.append(loss)
