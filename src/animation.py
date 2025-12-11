# animation.py
import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # Fixes blank window on Windows
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from perceptron_model import Perceptron, step
from utils import load_data

# Load dataset
X, y = load_data("../data/transactions.csv")

# Train perceptron
model = Perceptron(lr=0.1, epochs=50)
X_bias = np.insert(X, 0, 1, axis=1)
weights = np.ones(X_bias.shape[1])

# Create figure
fig, ax = plt.subplots(figsize=(8,6))

# Scatter points
colors = ['red' if label==1 else 'green' for label in y]
scatter = ax.scatter(X[:,0], X[:,1], c=colors, s=100)

# Set limits
ax.set_xlim(-0.1, 1.1)
ax.set_ylim(-0.1, 1.1)
ax.set_xlabel('Normalized Amount')
ax.set_ylabel('Feature 2')
ax.set_title('Perceptron Learning - Fraud Detection')

# Initialize line
line, = ax.plot([], [], 'b-', lw=2)

# Update function for animation
def update(frame):
    global weights
    # Pick a random sample
    i = np.random.randint(0, len(X))
    y_pred = step(np.dot(X_bias[i], weights))
    weights += 0.1 * (y[i] - y_pred) * X_bias[i]

    # Decision boundary: w0 + w1*x1 + w2*x2 = 0 → x2 = (-w0 - w1*x1)/w2
    if weights[2] != 0:
        x_vals = np.array([0, 1])
        y_vals = (-weights[0] - weights[1]*x_vals)/weights[2]
        line.set_data(x_vals, y_vals)
    return line,

# Create animation
ani = FuncAnimation(fig, update, frames=200, interval=100, blit=False)

# Optional: save as GIF
ani.save('../perceptron_animation.gif', writer='pillow')

plt.show()
