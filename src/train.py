from perceptron_model import Perceptron, step
from utils import load_data

print("Loading dataset...")
X, y = load_data("../data/transactions.csv")
print("Dataset loaded!")
print("X:", X)
print("y:", y)

model = Perceptron(lr=0.1, epochs=100)
print("Training model...")
model.fit(X, y)
print("Training completed!")
print("Weights learned:", model.weights)

y_pred = model.predict(X)
accuracy = sum(y_pred == y) / len(y)
print("Accuracy:", accuracy)
