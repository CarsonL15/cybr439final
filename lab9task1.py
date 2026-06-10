"""
CYBR 439: Lab 9 Task 1
Date:   June 8, 2026
"""

import numpy as np

# Training data from the lab
X = np.array([
    [0.1, 0.2],
    [0.2, 0.1],
    [0.3, 0.2],
    [0.2, 0.4],
    [0.4, 0.3],
    [0.6, 0.5],
    [0.7, 0.6],
    [0.8, 0.7],
    [0.9, 0.8],
    [0.6, 0.8],
    [0.7, 0.9],
])
y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])

eta = 0.1          # learning rate
max_epochs = 10

# Zero-initialize the weight vector and bias.
w = np.zeros(2)
b = 0.0

print(f"Initial: w = {w}, b = {b:.4f}")
print()

for epoch in range(1, max_epochs + 1):
    # Snapshot for the convergence check at the end of the epoch.
    w_prev = w.copy()
    b_prev = b

    # One epoch = one pass through every training record.
    for xi, yi in zip(X, y):
        # Perceptron prediction. With {0, 1} labels we threshold at 0.
        score = np.dot(w, xi) + b
        pred = 1 if score >= 0 else 0

        # Only update on a mistake. (y - pred) is +1, -1, or 0.
        if pred != yi:
            w = w + eta * (yi - pred) * xi
            b = b + eta * (yi - pred)

    print(f"Epoch {epoch}: w = [{w[0]:+.4f}, {w[1]:+.4f}], b = {b:+.4f}")

    # Stop if nothing moved during this epoch, perceptron has converged.
    if np.allclose(w, w_prev) and np.isclose(b, b_prev):
        print(f"\nConverged after epoch {epoch} (weights stopped changing).")
        break

# Test the two records the lab asked about.
print("\nTest predictions:")
test_records = [
    np.array([0.15, 0.10]),
    np.array([0.85, 0.75]),
]
for x_test in test_records:
    score = np.dot(w, x_test) + b
    label = 1 if score >= 0 else 0
    print(f"  x = [{x_test[0]:.2f}, {x_test[1]:.2f}] -> w*x + b = {score:+.4f}, class = {label}")