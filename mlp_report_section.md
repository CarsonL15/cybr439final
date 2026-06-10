# MLP (Multilayer Perceptron) — Methodology and Results

*Carson Layden — CYBR 439 Final Project*

## Methodology

### Implementation
The MLP is a from-scratch implementation adapted from my Lab 9 Task 2 code. The
forward pass, backpropagation, and gradient-descent update are all written by
hand in numpy. No machine-learning library is used for the network itself.
sklearn appears only for utility work that is not part of the model: the
train/test split, min-max scaling, and the metric calculations.

The Lab 9 version was a fixed 3 → 4 → 1 network trained full-batch on 10
samples. For this project I generalized it three ways:

1. **Configurable depth.** Hidden layers are passed as a list, so `[64]` is one
   hidden layer and `[64, 32]` is two.
2. **Mini-batch gradient descent.** The training set has ~188k rows, so a single
   full-batch step per epoch is wasteful. The network shuffles each epoch and
   updates on batches of 256.
3. **Swappable activation.** Lab 9 used sigmoid everywhere. The hidden layers
   can now use sigmoid, ReLU, or tanh. The baseline uses **ReLU** to match the
   architecture on our progress slide; sigmoid (what Lab 9 used) stays in the
   activation sweep as a comparison point. The output layer is always sigmoid
   because this is binary classification and I want a probability out. Loss is
   MSE, kept from the Lab 9 derivation.

Weights are initialized scaled by fan-in (He variance for ReLU, Xavier-style
otherwise) so deeper networks neither saturate nor blow up at the start.

### Optimizer: Adam vs plain gradient descent
The progress presentation listed Adam as the planned optimizer. The actual
implementation uses **plain mini-batch gradient descent**, not Adam. This is a
direct consequence of the from-scratch constraint: the network is adapted from
my Lab 9 code, which derives and applies vanilla gradient descent by hand, and
adding Adam's per-parameter moment estimates would have meant writing an
optimizer the lab never covered. In practice it did not meaningfully affect the
results. Because PhiUSIIL is near-separable (see below), plain GD at lr=0.1
converges to F1 ≈ 0.999 within 20 epochs; Adam's main advantages (faster
convergence, less learning-rate sensitivity) would mostly shorten training, not
raise the ceiling. The learning-rate sweep is where that sensitivity shows up,
and it is worth noting Adam would likely have flattened the gap between the
0.001 and 0.1 runs.

### Preprocessing
This follows what we committed to in the proposal:

- Dropped the five string columns (`FILENAME`, `URL`, `Domain`, `TLD`, `Title`).
  These are not numeric features and would either leak the label or explode the
  input dimension. This leaves **50 numeric features** (the "56" in the dataset
  name counts the string-derived columns the paper describes).
- Min-max scaled every feature to [0, 1]. The scaler is fit on the training
  split only and then applied to the test split, so the test set's range never
  leaks into training.
- Stratified 80/20 train/test split, preserving the ~57% legit / 43% phish
  class balance in both halves. Result: 188,636 train / 47,159 test.

### Evaluation
PhiUSIIL labels legitimate URLs as 1 and phishing URLs as 0. We treat phishing
as the positive class throughout, since recall on phishing is the operationally
meaningful metric (a missed phishing URL is the costly error). All precision,
recall, and F1 numbers below are therefore computed with phishing (label 0) as
the positive class.

Primary metric is **F1** on the phishing class, reported alongside accuracy,
precision, recall, and the confusion matrix. I also measure **mean inference
time per URL** by timing the forward pass over the entire test set and dividing
by the number of rows. Inference time is the most useful axis for comparing
against the Decision Tree and KNN, since all three models score near-perfect
accuracy on this dataset.

## Results

### Baseline (50 → 64 → 1, ReLU, lr=0.1, 20 epochs)

| Metric | Value |
|---|---|
| Accuracy | 0.9993 |
| Precision | 0.9999 |
| Recall | 0.9986 |
| F1 | 0.9992 |
| Inference | 0.0003 ms/URL |

Confusion matrix (phishing = positive): 20,160 phishing caught, 29 phishing
missed, 26,967 legit correct, 3 legit flagged. The model's errors are mostly
phishing URLs slipping through (false negatives) rather than legit sites being
blocked.

### A note on the headline numbers
Every reasonable configuration scores above 99%. This is a property of the
PhiUSIIL dataset, not a sign the MLP is doing something unusually clever. The
`URLSimilarityIndex` feature is so strongly aligned with the label that the
classes are almost linearly separable. For a defensive-AI context this is worth
calling out directly: a model that posts 99.9% accuracy on a near-separable
benchmark tells you little about how it would hold up against an adversary who
crafts URLs specifically to move that feature. The interesting differences
between configurations show up in **how the model degrades** (the learning-rate
sweep) and in **inference cost**, not in the top-line accuracy.

### Hyperparameter experiments
One variable was swept at a time; everything else stayed at the baseline.

**Hidden layer size** — More capacity barely moves accuracy because the problem
is easy, but it does cost inference time. The two-layer `[64, 32]` network was
the best of the architecture variants (F1 0.9996).

| Hidden | F1 | Inference (ms/URL) | Train (s) |
|---|---|---|---|
| 32 | 0.9993 | 0.00009 | 2.0 |
| 64 | 0.9992 | 0.00023 | 2.4 |
| 128 | 0.9992 | 0.00038 | 3.8 |
| 64,32 | 0.9996 | 0.00025 | 3.4 |

**Learning rate** — This sweep shows the clearest signal. With only 20 epochs a
small learning rate has not converged, so it underfits badly. This is the most
honest demonstration that the network is actually learning rather than relying
on a trivial feature.

| LR | F1 | Accuracy |
|---|---|---|
| 0.001 | 0.9756 | 0.9792 |
| 0.01 | 0.9926 | 0.9937 |
| 0.1 | 0.9992 | 0.9993 |

**Activation function** — ReLU and tanh both edged out sigmoid, and ReLU was the
cheapest at inference. ReLU/tanh reach F1 0.9992 versus sigmoid's 0.9976.

| Activation | F1 | Inference (ms/URL) |
|---|---|---|
| sigmoid | 0.9976 | 0.00064 |
| relu | 0.9992 | 0.00019 |
| tanh | 0.9992 | 0.00039 |

**Best overall:** the `[64, 32]` ReLU network, F1 0.9996 (15 false negatives, 0
false positives out of 47,159 test URLs).

### Figures (in this folder)
- `confusion_best.png` — confusion matrix heatmap for the best config
- `sweep_lr_f1.png` — learning rate vs F1 (clearest trend)
- `sweep_hidden_f1.png` — hidden size vs F1
- `sweep_activation_f1.png` — activation vs F1
- `sweep_hidden_infer.png` — hidden size vs inference time
- `mlp_results.csv` — full results table for every run

## Takeaways
- The from-scratch MLP reaches F1 ≈ 0.999 on PhiUSIIL, on par with what we
  expect from the Decision Tree and KNN.
- On near-separable data, hyperparameters mostly affect convergence speed and
  inference cost rather than final accuracy. Learning rate is the exception:
  too small and 20 epochs is not enough to converge.
- For the three-model comparison, the MLP's edge is constant-time inference
  (~0.0001–0.0006 ms/URL) that does not depend on the training set size the way
  KNN does.
