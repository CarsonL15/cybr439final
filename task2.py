"""
CYBR 439: Lab 9 Task 2
Date:   June 8, 2026
"""

import numpy as np

# Seed so the random init is reproducible across runs.
np.random.seed(42)

# Training data from the lab
X = np.array([
    [0.70, 0.65, 0.60],
    [0.20, 0.15, 0.10],
    [0.90, 0.85, 0.80],
    [0.10, 0.10, 0.05],
    [0.60, 0.55, 0.50],
    [0.25, 0.20, 0.15],
    [0.80, 0.75, 0.70],
    [0.30, 0.25, 0.20],
    [0.65, 0.60, 0.55],
    [0.15, 0.10, 0.10],
])
# Targets as a column vector so shape matches the network's output.
y = np.array([[1], [0], [1], [0], [1], [0], [1], [0], [1], [0]], dtype=float)

# Hyperparameters
eta = 0.2
epochs = 500
n_input = X.shape[1]
n_hidden = 4
n_output = 1
N = len(X)

# Random weight init in a small range so sigmoid does not saturate at start.
W1 = np.random.uniform(-0.5, 0.5, (n_input, n_hidden))
b1 = np.random.uniform(-0.5, 0.5, (1, n_hidden))
W2 = np.random.uniform(-0.5, 0.5, (n_hidden, n_output))
b2 = np.random.uniform(-0.5, 0.5, (1, n_output))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


for epoch in range(1, epochs + 1):
    # Forward pass
    z1 = X @ W1 + b1
    a1 = sigmoid(z1)
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)

    # MSE loss across all samples
    loss = np.mean((a2 - y) ** 2)

    # Backprop. Sigmoid derivative is a*(1-a) which lets us reuse activations.
    # Output layer
    dL_da2 = 2 * (a2 - y) / N
    dz2 = dL_da2 * a2 * (1 - a2)
    dW2 = a1.T @ dz2
    db2 = np.sum(dz2, axis=0, keepdims=True)

    # Hidden layer
    da1 = dz2 @ W2.T
    dz1 = da1 * a1 * (1 - a1)
    dW1 = X.T @ dz1
    db1 = np.sum(dz1, axis=0, keepdims=True)

    # Gradient descent step
    W1 -= eta * dW1
    b1 -= eta * db1
    W2 -= eta * dW2
    b2 -= eta * db2

    # Print loss every 100 epochs as the lab requested.
    if epoch % 100 == 0:
        print(f"Epoch {epoch:>3}: loss = {loss:.6f}")

# Final predictions to confirm the network actually learned the pattern.
print("\nFinal predictions on training data:")
final = sigmoid(sigmoid(X @ W1 + b1) @ W2 + b2)
for xi, yi, pred in zip(X, y, final):
    pred_class = 1 if pred[0] >= 0.5 else 0
    print(f"  x = {xi}, y = {int(yi[0])}, predicted = {pred[0]:.4f} -> class {pred_class}")