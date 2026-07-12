import numpy as np

class KNeighboursClassifier:

    def __init__(self,k=3):
        self.k=k
    
    def fit(self,X,y):
        self.X_train=X
        self.y_train=y
    
    def euclidean_distance(self,x1,x2):
        return np.sqrt(np.sum((x1-x2)**2))
    
    def _predict(self, x):
        distances = []
        for x_train in self.X_train:
            distance=self.euclidean_distance(x,x_train)
            distances.append(distance)
        k_indices= np.argsort(distances)[:self.k]
        k_labels = [self.y_train[i] for i in k_indices]
        prediction= np.bincount(k_labels).argmax()
        return prediction
    
    def predict(self, X):
        predictions = []

        for x in X:
            prediction = self._predict(x)
            predictions.append(prediction)

        return np.array(predictions) 
    