"""
CYBR 439 Final Project: three-model comparison
Carson Layden

Merges the MLP, Decision Tree, and KNN results into one table and a grouped bar
chart for the slides. Each model writes a small JSON file with its metrics; this
script reads whatever is present and fills the rest with placeholders so it still
runs before Angel's and Bryce's numbers land.

Expected files (any missing one falls back to a placeholder row):
  metrics_mlp.json   <- written by this repo (run with --write-mlp)
  metrics_dt.json    <- Angel's decision tree
  metrics_knn.json   <- Bryce's KNN

Each JSON should look like:
  {"accuracy": 0.999, "precision": 0.999, "recall": 0.999,
   "f1": 0.999, "inference_ms_per_url": 0.01}
"""

import sys
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = [
    ("MLP", "metrics_mlp.json"),
    ("Decision Tree", "metrics_dt.json"),
    ("KNN", "metrics_knn.json"),
]
PLACEHOLDER = {"accuracy": None, "precision": None, "recall": None,
               "f1": None, "inference_ms_per_url": None}


def write_mlp_metrics():
    """Train the best MLP config and dump its metrics so the table can use them."""
    from mlp_phishing import MLP, load_data, evaluate
    data = load_data("PhiUSIIL_Phishing_URL_Dataset.csv")
    X_train, X_test, y_train, y_test, _ = data
    # Report the baseline config (50 -> 64 -> 1, ReLU) so the comparison row
    # matches the architecture we present, not a cherry-picked best.
    model = MLP(n_input=X_train.shape[1], hidden_sizes=[64],
                activation="relu", lr=0.1, epochs=20, batch_size=256)
    model.fit(X_train, y_train, verbose=False)
    m = evaluate(model, X_test, y_test)
    out = {k: m[k] for k in PLACEHOLDER}
    with open("metrics_mlp.json", "w") as f:
        json.dump(out, f, indent=2)
    print("wrote metrics_mlp.json:", out)


def load_metrics():
    rows = []
    for name, path in MODELS:
        try:
            with open(path) as f:
                m = json.load(f)
        except FileNotFoundError:
            m = dict(PLACEHOLDER)
            print(f"(no {path} yet, using placeholder for {name})")
        rows.append((name, m))
    return rows


def print_table(rows):
    print(f"\n{'Model':<15}{'Acc':>8}{'Prec':>8}{'Rec':>8}{'F1':>8}{'ms/URL':>10}")
    print("-" * 57)
    for name, m in rows:
        def fmt(v, w, p):
            return f"{v:>{w}.{p}f}" if v is not None else f"{'--':>{w}}"
        print(f"{name:<15}{fmt(m['accuracy'],8,4)}{fmt(m['precision'],8,4)}"
              f"{fmt(m['recall'],8,4)}{fmt(m['f1'],8,4)}"
              f"{fmt(m['inference_ms_per_url'],10,5)}")


def plot_comparison(rows, path="comparison_f1.png"):
    have = [(n, m) for n, m in rows if m["f1"] is not None]
    if not have:
        print("nothing to plot yet (no model metrics present)")
        return
    names = [n for n, _ in have]
    f1s = [m["f1"] for _, m in have]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(names, f1s, color=["#4477aa", "#ee6677", "#228833"][:len(names)])
    ax.set_ylabel("F1 (phishing)")
    ax.set_title("Model comparison: F1 on PhiUSIIL")
    lo = min(f1s)
    ax.set_ylim(max(0.0, lo - 0.01), 1.0005)
    for b, v in zip(bars, f1s):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}",
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    if "--write-mlp" in sys.argv:
        write_mlp_metrics()

    rows = load_metrics()
    print_table(rows)
    plot_comparison(rows)
