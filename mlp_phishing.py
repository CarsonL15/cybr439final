"""
CYBR 439 Final Project: MLP for phishing URL detection
Carson Layden

From-scratch multilayer perceptron adapted from my Lab 9 Task 2 code.
Same idea as the lab (forward pass, manual backprop, gradient descent) but
generalized so I can stack hidden layers, swap the activation function, and
train with mini-batches since PhiUSIIL has ~188k training rows instead of 10.

No sklearn is used for the network itself. sklearn only shows up for the
boring utility work (split, scaling, metrics) in the load/eval helpers.
"""

import time
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# String columns get dropped before training. They are not numeric features,
# and FILENAME/URL/Title would just leak the answer or blow up the input dim.
STRING_COLS = ["FILENAME", "URL", "Domain", "TLD", "Title"]
LABEL_COL = "label"


# ----------------------------------------------------------------------------
# Activation functions. Each one returns the activation and we keep a matching
# derivative that works off whatever we cached during the forward pass.
# ----------------------------------------------------------------------------
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_deriv(a):
    # a is sigmoid(z) already, so the derivative reuses it. Same trick as Lab 9.
    return a * (1.0 - a)


def tanh(z):
    return np.tanh(z)


def tanh_deriv(a):
    return 1.0 - a ** 2


def relu(z):
    return np.maximum(0.0, z)


def relu_deriv(a):
    # a = max(0, z), so the slope is 1 wherever the unit fired and 0 otherwise.
    return (a > 0).astype(a.dtype)


ACTIVATIONS = {
    "sigmoid": (sigmoid, sigmoid_deriv),
    "tanh": (tanh, tanh_deriv),
    "relu": (relu, relu_deriv),
}


class MLP:
    """
    Plain feed-forward network trained with mini-batch gradient descent.

    hidden_sizes is a list, so [64] is one hidden layer and [64, 32] is two.
    The hidden layers use whatever activation you pick, but the output is always
    sigmoid because this is binary classification and I want a probability out.
    Loss is MSE to stay consistent with the Lab 9 derivation.
    """

    def __init__(self, n_input, hidden_sizes, activation="sigmoid",
                 lr=0.1, epochs=20, batch_size=256, seed=42):
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.activation_name = activation
        self.act, self.act_deriv = ACTIVATIONS[activation]

        rng = np.random.default_rng(seed)

        # Layer sizes end to end: inputs, every hidden layer, then 1 output.
        sizes = [n_input] + list(hidden_sizes) + [1]
        self.W = []
        self.b = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            # Scale the init by fan-in so deep-ish nets don't saturate or blow up.
            # ReLU likes the bigger He variance, sigmoid/tanh like Xavier.
            scale = np.sqrt(2.0 / fan_in) if activation == "relu" else np.sqrt(1.0 / fan_in)
            self.W.append(rng.normal(0.0, scale, (fan_in, fan_out)))
            self.b.append(np.zeros((1, fan_out)))

    def _forward(self, X):
        # Walk the layers, caching each activation for backprop. The last layer
        # is forced through sigmoid; everything before it uses self.act.
        activations = [X]
        a = X
        n_layers = len(self.W)
        for i in range(n_layers):
            z = a @ self.W[i] + self.b[i]
            a = sigmoid(z) if i == n_layers - 1 else self.act(z)
            activations.append(a)
        return activations

    def _backward(self, activations, y):
        # Standard backprop. Start from the output error and push it back.
        n_layers = len(self.W)
        N = y.shape[0]
        grads_W = [None] * n_layers
        grads_b = [None] * n_layers

        a_out = activations[-1]
        # d(MSE)/d(a_out) then through the sigmoid output, same as the lab.
        dz = (2.0 * (a_out - y) / N) * sigmoid_deriv(a_out)

        for i in reversed(range(n_layers)):
            a_prev = activations[i]
            grads_W[i] = a_prev.T @ dz
            grads_b[i] = np.sum(dz, axis=0, keepdims=True)
            if i > 0:
                # Propagate into the previous (hidden) layer's activation.
                da = dz @ self.W[i].T
                dz = da * self.act_deriv(activations[i])
        return grads_W, grads_b

    def fit(self, X, y, verbose=True):
        N = X.shape[0]
        rng = np.random.default_rng(0)

        for epoch in range(1, self.epochs + 1):
            # Shuffle every epoch so batches aren't stuck in dataset order.
            order = rng.permutation(N)
            X_shuf, y_shuf = X[order], y[order]

            for start in range(0, N, self.batch_size):
                xb = X_shuf[start:start + self.batch_size]
                yb = y_shuf[start:start + self.batch_size]
                acts = self._forward(xb)
                gW, gb = self._backward(acts, yb)
                for i in range(len(self.W)):
                    self.W[i] -= self.lr * gW[i]
                    self.b[i] -= self.lr * gb[i]

            if verbose and (epoch % 5 == 0 or epoch == 1):
                # Full-set loss is just for a sanity readout, not used in training.
                out = self._forward(X)[-1]
                loss = np.mean((out - y) ** 2)
                print(f"  epoch {epoch:>3}: train MSE = {loss:.6f}")

        return self

    def predict_proba(self, X):
        return self._forward(X)[-1]

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


# ----------------------------------------------------------------------------
# Data + evaluation helpers. sklearn is fine here; none of this is the network.
# ----------------------------------------------------------------------------
def load_data(csv_path, test_size=0.2, seed=42):
    import pandas as pd

    df = pd.read_csv(csv_path)
    df = df.drop(columns=STRING_COLS)

    y = df[LABEL_COL].values.astype(float).reshape(-1, 1)
    X = df.drop(columns=[LABEL_COL]).values.astype(float)
    feature_names = df.drop(columns=[LABEL_COL]).columns.tolist()

    # Stratify so the 57/43 class balance is preserved in both splits.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    # Fit the scaler on train only. Touching test here would leak its range.
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, feature_names


def evaluate(model, X_test, y_test):
    """Run the test set, time inference, and return a dict of metrics."""
    y_true = y_test.astype(int).ravel()

    # Time the whole test set forward pass, then report per-URL mean.
    start = time.perf_counter()
    proba = model.predict_proba(X_test)
    elapsed = time.perf_counter() - start
    y_pred = (proba >= 0.5).astype(int).ravel()

    # PhiUSIIL encodes legit=1, phish=0. We want recall on phishing, so phishing
    # is the positive class: pos_label=0 on the per-class metrics.
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=0, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=0, zero_division=0),
        "confusion_matrix": cm,
        "inference_ms_per_url": (elapsed / len(X_test)) * 1000.0,
    }


def print_report(name, metrics):
    print(f"\n=== {name} ===")
    print(f"  accuracy : {metrics['accuracy']:.4f}")
    print(f"  precision: {metrics['precision']:.4f}")
    print(f"  recall   : {metrics['recall']:.4f}")
    print(f"  f1       : {metrics['f1']:.4f}")
    print(f"  inference: {metrics['inference_ms_per_url']:.5f} ms/URL")
    # cm is indexed by sorted labels [0, 1] = [phish, legit] in PhiUSIIL.
    cm = metrics["confusion_matrix"]
    print(f"  confusion matrix (rows=true, cols=pred):")
    print(f"      phish  legit")
    print(f"  phish {cm[0,0]:>7} {cm[0,1]:>6}")
    print(f"  legit {cm[1,0]:>7} {cm[1,1]:>6}")


if __name__ == "__main__":
    CSV = "PhiUSIIL_Phishing_URL_Dataset.csv"

    print("Loading and preprocessing...")
    X_train, X_test, y_train, y_test, feats = load_data(CSV)
    print(f"  features: {len(feats)}")
    print(f"  train:    {X_train.shape[0]} rows")
    print(f"  test:     {X_test.shape[0]} rows")

    # Baseline architecture from the progress slide: 50 -> 64 -> 1, ReLU, GD.
    print("\nTraining baseline MLP (50 -> 64 -> 1, ReLU)...")
    model = MLP(n_input=X_train.shape[1], hidden_sizes=[64],
                activation="relu", lr=0.1, epochs=20, batch_size=256)
    model.fit(X_train, y_train)

    metrics = evaluate(model, X_test, y_test)
    print_report("Baseline MLP", metrics)
