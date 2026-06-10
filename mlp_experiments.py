"""
CYBR 439 Final Project: MLP hyperparameter experiments
Carson Layden

Runs three sweeps on the from-scratch MLP and saves a results table plus the
plots I need for slides. Everything imports the network from mlp_phishing so
there's a single source of truth for the model code.

Sweeps (one variable at a time, everything else held at the baseline):
  1. hidden layer size:   [32], [64], [128], [64, 32]
  2. learning rate:       0.001, 0.01, 0.1
  3. activation function: sigmoid, relu, tanh
"""

import time
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")  # no display on this machine, just write PNGs
import matplotlib.pyplot as plt

from mlp_phishing import MLP, load_data, evaluate, print_report

CSV = "PhiUSIIL_Phishing_URL_Dataset.csv"

# Baseline config every sweep falls back to when it isn't the variable.
# ReLU matches the architecture on the progress slide; sigmoid (Lab 9's choice)
# still shows up in the activation sweep as a comparison point.
BASE = dict(hidden_sizes=[64], activation="relu", lr=0.1,
            epochs=20, batch_size=256)


def run_one(X_train, y_train, X_test, y_test, label, **cfg):
    """Train one config, time it, and fold the train time into the metrics."""
    print(f"\n[{label}] training {cfg}")
    t0 = time.perf_counter()
    model = MLP(n_input=X_train.shape[1], **cfg)
    model.fit(X_train, y_train, verbose=False)
    train_s = time.perf_counter() - t0

    m = evaluate(model, X_test, y_test)
    m["label"] = label
    m["train_seconds"] = train_s
    m["config"] = str(cfg)
    print(f"  acc={m['accuracy']:.4f} f1={m['f1']:.4f} "
          f"train={train_s:.1f}s infer={m['inference_ms_per_url']:.5f}ms")
    return m


def sweep_hidden(data):
    X_train, X_test, y_train, y_test, _ = data
    results = []
    for hs in [[32], [64], [128], [64, 32]]:
        cfg = dict(BASE)
        cfg["hidden_sizes"] = hs
        label = "x".join(str(h) for h in hs)
        results.append(run_one(X_train, y_train, X_test, y_test,
                               f"hidden={label}", **cfg))
    return results


def sweep_lr(data):
    X_train, X_test, y_train, y_test, _ = data
    results = []
    for lr in [0.001, 0.01, 0.1]:
        cfg = dict(BASE)
        cfg["lr"] = lr
        results.append(run_one(X_train, y_train, X_test, y_test,
                               f"lr={lr}", **cfg))
    return results


def sweep_activation(data):
    X_train, X_test, y_train, y_test, _ = data
    results = []
    for act in ["sigmoid", "relu", "tanh"]:
        cfg = dict(BASE)
        cfg["activation"] = act
        results.append(run_one(X_train, y_train, X_test, y_test,
                               f"act={act}", **cfg))
    return results


# ----------------------------------------------------------------------------
# Plotting. All charts get written to PNG so I can drop them straight in slides.
# ----------------------------------------------------------------------------
def plot_confusion(metrics, title, path):
    cm = metrics["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    # cm is indexed by sorted labels [0, 1] = [phish, legit] in PhiUSIIL.
    ax.set_xticks([0, 1], ["phish", "legit"])
    ax.set_yticks([0, 1], ["phish", "legit"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    # Annotate each cell, picking text color so it stays readable on dark cells.
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  wrote {path}")


def plot_metric_bars(results, value_key, title, ylabel, path, log_x=False):
    labels = [r["label"] for r in results]
    values = [r[value_key] for r in results]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, values, color="#4477aa")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=20)
    # Phishing F1 lives near 1.0, so zoom the y-axis to make differences visible.
    if value_key in ("f1", "accuracy"):
        lo = min(values)
        ax.set_ylim(max(0.0, lo - 0.01), 1.0005)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}",
                ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  wrote {path}")


def save_table(all_results, path):
    cols = ["label", "accuracy", "precision", "recall", "f1",
            "inference_ms_per_url", "train_seconds", "config"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in all_results:
            w.writerow([
                r["label"],
                f"{r['accuracy']:.4f}",
                f"{r['precision']:.4f}",
                f"{r['recall']:.4f}",
                f"{r['f1']:.4f}",
                f"{r['inference_ms_per_url']:.5f}",
                f"{r['train_seconds']:.2f}",
                r["config"],
            ])
    print(f"  wrote {path}")


if __name__ == "__main__":
    print("Loading and preprocessing...")
    data = load_data(CSV)
    X_train, X_test, y_train, y_test, feats = data
    print(f"  {len(feats)} features, {X_train.shape[0]} train / {X_test.shape[0]} test")

    print("\n--- Sweep 1: hidden layer size ---")
    hidden_results = sweep_hidden(data)

    print("\n--- Sweep 2: learning rate ---")
    lr_results = sweep_lr(data)

    print("\n--- Sweep 3: activation function ---")
    act_results = sweep_activation(data)

    all_results = hidden_results + lr_results + act_results
    print("\n--- Saving table + plots ---")
    save_table(all_results, "mlp_results.csv")

    # F1 is the primary metric, so each sweep gets an F1 bar chart.
    plot_metric_bars(hidden_results, "f1", "Hidden layer size vs F1",
                     "F1 (phishing)", "sweep_hidden_f1.png")
    plot_metric_bars(lr_results, "f1", "Learning rate vs F1",
                     "F1 (phishing)", "sweep_lr_f1.png")
    plot_metric_bars(act_results, "f1", "Activation vs F1",
                     "F1 (phishing)", "sweep_activation_f1.png")

    # Inference time matters for the cross-model comparison, so chart it too.
    plot_metric_bars(hidden_results, "inference_ms_per_url",
                     "Hidden layer size vs inference time",
                     "ms per URL", "sweep_hidden_infer.png")

    # Confusion matrix heatmap for the best F1 config across every run.
    best = max(all_results, key=lambda r: r["f1"])
    plot_confusion(best, f"Best MLP confusion ({best['label']})",
                   "confusion_best.png")
    print(f"\nBest config by F1: {best['label']} (f1={best['f1']:.4f})")
