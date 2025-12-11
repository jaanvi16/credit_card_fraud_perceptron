# perceptron_model.py
import numpy as np

def step(x):
    return 1 if x > 0 else 0

class Perceptron:
    def __init__(self, lr=0.1, epochs=50):
        self.lr = lr
        self.epochs = epochs
        self.weights = None

    def fit(self, X, y):
        X = np.insert(X, 0, 1, axis=1)  # Add bias
        self.weights = np.ones(X.shape[1])

        for _ in range(self.epochs):
            for i in range(len(X)):
                y_pred = step(np.dot(X[i], self.weights))
                self.weights += self.lr * (y[i] - y_pred) * X[i]

    def predict(self, X):
        X = np.insert(X, 0, 1, axis=1)
        return [step(np.dot(x, self.weights)) for x in X]
