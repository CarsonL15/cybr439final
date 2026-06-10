# CYBR 439 Final Project — MLP for Phishing URL Detection

Carson Layden's MLP component for our three-model comparison (KNN / Decision
Tree / MLP) on the PhiUSIIL Phishing URL Dataset.

The MLP is implemented from scratch in numpy (forward pass, backprop, and
gradient descent all by hand, adapted from Lab 9). sklearn is used only for
utilities: train/test split, min-max scaling, and metric calculations.

## Dataset

The dataset is not committed (56 MB). Download it from UCI and drop the CSV in
this folder:

- PhiUSIIL Phishing URL Dataset (UCI, 2024): https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
- Expected filename: `PhiUSIIL_Phishing_URL_Dataset.csv`

235,795 URLs (134,850 legitimate / 100,945 phishing), 56 columns. After dropping
the 5 string columns (FILENAME, URL, Domain, TLD, Title) there are 50 numeric
features. Note the label encoding: legit = 1, phishing = 0. Phishing is treated
as the positive class throughout.

## Files

| File | What it does |
|---|---|
| `mlp_phishing.py` | From-scratch `MLP` class + preprocessing/eval helpers. Run for the baseline (50 -> 64 -> 1, ReLU). |
| `mlp_experiments.py` | Hyperparameter sweeps (hidden size, learning rate, activation). Writes `mlp_results.csv` and the plots. |
| `comparison.py` | Merges all 3 models' metrics into one table + chart. Reads `metrics_*.json`. |
| `mlp_report_section.md` | Report section: methodology + results for the MLP. |
| `mlp_results.csv` | Full sweep results table. |
| `metrics_mlp.json` | MLP metrics for the cross-model comparison. |
| `*.png` | Confusion matrix heatmap + sweep charts for slides. |

## Running

```bash
pip install numpy pandas scikit-learn matplotlib

python3 mlp_phishing.py        # baseline train + eval
python3 mlp_experiments.py     # sweeps -> mlp_results.csv + PNGs
python3 comparison.py --write-mlp   # write metrics_mlp.json + comparison table
```

## Cross-model comparison

Each teammate writes a small JSON of their metrics so `comparison.py` can merge
them. Use phishing (label 0) as the positive class for precision/recall/F1 so
all three rows are comparable:

```json
{"accuracy": 0.999, "precision": 0.999, "recall": 0.999,
 "f1": 0.999, "inference_ms_per_url": 0.01}
```

Files: `metrics_mlp.json` (this repo), `metrics_dt.json` (decision tree),
`metrics_knn.json` (knn).
