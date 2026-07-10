from arc.losses.mse import MeanSquaredError
import numpy as np
class MultipleLinearRegression:

    def __init__(self):
        self.weights = []
        self.bias = 0.0
        self.loss_history=[]

    def predict(self,X):
        return X @ self.weights + self.bias
    
    def fit(self,X,y,learning_rate,epochs):
        self.loss_history=[]
        mse=MeanSquaredError()
        if len(X) != len(y) or learning_rate <= 0 or epochs <= 0:
            raise ValueError("enter only valid inputs")
        self.weights=np.zeros(X.shape[1])
        for _ in range(epochs):
            y_pred= self.predict(X)
            loss=mse.calculate(y,y_pred)
            weight_gradient=((X.T @ (y_pred-y))/len(y))*2
            bias_gradient=((np.sum(y_pred-y))/len(y))*2
            new_weights=self.weights-(learning_rate*weight_gradient)
            new_bias=self.bias-(learning_rate*bias_gradient)
            self.weights=new_weights
            self.bias=new_bias
            self.loss_history.append(loss)