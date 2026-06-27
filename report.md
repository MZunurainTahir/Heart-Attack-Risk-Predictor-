# Heart Attack Risk Predictor — Detailed Report

## 1. Problem Statement

Cardiovascular disease is the leading cause of death globally. This project builds a binary classifier that predicts whether a patient is at elevated risk of heart disease (a direct precursor to heart attack) using 13 routinely-collected clinical measurements: age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, ECG results, max heart rate, exercise-induced angina, ST depression, ST slope, number of major vessels, and thalassemia status.

**Goal:** maximize **recall** on the positive (at-risk) class — in a screening context, missing a true at-risk patient (false negative) is more costly than flagging a healthy patient for further testing (false positive).

## 2. Dataset

- **Source:** UCI Machine Learning Repository — Heart Disease Data Set (Cleveland subset)
- **Size:** 303 patient records, 13 features + 1 binary target → 302 after removing 1 exact duplicate row found during data quality checks
- **Class balance:** 165 positive (54.5%) vs 138 negative (45.5%) in the raw data — reasonably balanced, no resampling needed
- **Missing values:** none
- Full column definitions are in [`data/DATA_DICTIONARY.md`](../data/DATA_DICTIONARY.md)

### 2.1 Target Distribution

![Target Distribution](figures/01_target_distribution.png)

### 2.2 Feature Correlations with Target

![Correlation Heatmap](figures/02_correlation_heatmap.png)

The features most correlated with heart disease risk are:

| Feature | Correlation with target | Clinical interpretation |
|---|---|---|
| `cp` (chest pain type) | +0.43 | Certain chest pain types are strong positive indicators |
| `thalach` (max heart rate) | +0.42 | Higher achievable heart rate associates with lower risk in this cohort |
| `exang` (exercise angina) | −0.44 | Exercise-induced angina strongly associates with risk |
| `oldpeak` (ST depression) | −0.43 | Larger ST depression associates with risk |
| `ca` (major vessels) | −0.41 | More vessels colored by fluoroscopy associates with risk |
| `slope` | +0.34 | Slope of peak exercise ST segment |
| `thal` | −0.34 | Thalassemia status |

These align with established cardiology risk factors, which is a good sanity check that the dataset behaves as expected.

### 2.3 Age & Cholesterol Distributions by Target

![Age and Cholesterol](figures/03_age_chol_distribution.png)

### 2.4 Clinical Feature Boxplots by Target

![Boxplots](figures/04_clinical_feature_boxplots.png)

## 3. Methodology

### 3.1 Preprocessing
- Train/test split: 80/20, stratified by target, `random_state=42`
- Numeric features (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`, `ca`) standardized (zero mean, unit variance) using a **from-scratch StandardScaler**, fit only on the training set to avoid data leakage
- Categorical features used as-is (already small-integer encoded in the source data)

### 3.2 Models Implemented

**A. From-scratch Logistic Regression** (`src/logistic_regression_scratch.py`), implementing the model:

```
z = w·x + b
p = sigmoid(z) = 1 / (1 + e^(-z))
```

trained by minimizing binary cross-entropy loss:

```
J(w,b) = -(1/m) * Σ [ y*log(p) + (1-y)*log(1-p) ]
```

with gradients:

```
dJ/dw = (1/m) * Xᵗ·(p - y)
dJ/db = (1/m) * Σ(p - y)
```

implemented in **three optimization variants**:
1. **Batch Gradient Descent (GD)** — full dataset gradient per step
2. **Stochastic Gradient Descent (SGD)** — one random sample per step
3. **Mini-batch Gradient Descent** — random batch of 16 samples per step

**B. sklearn LogisticRegression** — used as the benchmark baseline (LBFGS solver).

All metrics (accuracy, precision, recall, F1, ROC-AUC) are also implemented from scratch in `src/evaluate.py` and were validated against `sklearn.metrics` on synthetic data to machine precision before being trusted for this report.

### 3.3 Training Loss Curves

![Loss Curves](figures/05_loss_curves_gd_sgd_minibatch.png)

This chart demonstrates the theoretical behavior of each optimizer in practice: **GD and Mini-batch converge smoothly**, while **SGD's per-step noise is clearly visible** as a jittery curve around the same overall loss level — exactly as expected from the math, since SGD's gradient estimate has much higher variance (one sample) than GD's (full dataset).

## 4. Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Train Time |
|---|---|---|---|---|---|---|
| Logistic Regression (GD, scratch) | 0.787 | 0.763 | **0.879** | 0.817 | 0.871 | 0.12s |
| Logistic Regression (SGD, scratch) | 0.770 | 0.757 | 0.848 | 0.800 | 0.851 | 0.23s |
| Logistic Regression (Mini-batch, scratch) | 0.787 | 0.763 | **0.879** | 0.817 | 0.871 | 0.21s |
| **Logistic Regression (sklearn)** | 0.787 | 0.763 | **0.879** | 0.817 | 0.865 | **0.006s** |

### 4.1 Confusion Matrices

![Confusion Matrices](figures/06_confusion_matrices.png)

### 4.2 ROC Curves

![ROC Curves](figures/07_roc_curves.png)

### 4.3 3D Decision Surface

A 3D visualization using the three most clinically relevant continuous features (age, max heart rate, ST depression) shows how a logistic regression decision plane separates the two classes in this reduced feature space (the full model uses all 13 features; this is for visual intuition only):

![3D Decision Surface](figures/08_3d_decision_surface.png)

## 5. Discussion

- The **from-scratch GD and Mini-batch implementations match sklearn's accuracy, precision, recall, and F1 score exactly** (0.787 / 0.763 / 0.879 / 0.817), confirming the gradient derivation and implementation are mathematically correct — these aren't approximations, they converge to essentially the same decision boundary as a production-grade library.
- **SGD underperforms slightly** (accuracy 0.770 vs 0.787) because a single noisy sample per step makes convergence to the precise optimum harder within a fixed iteration budget — this is the expected bias/variance tradeoff of SGD vs full-batch methods.
- **sklearn is ~20-40x faster** to train because it uses a quasi-Newton solver (LBFGS) with analytical second-order information, rather than plain first-order gradient descent. This is the practical reason production systems use library implementations — the from-scratch versions exist here to demonstrate the underlying mathematics, not to compete on speed.
- **Recall (0.879) was prioritized** as the key metric given the screening use case: of all 33 truly at-risk patients in the test set, only 4 were missed (false negatives).

## 6. Limitations & Honest Caveats

- **Sample size is small** (302 patients) — a single-institution Cleveland cohort from the late 1980s. Generalization to other populations is not guaranteed.
- **This is a portfolio/educational project**, not a validated clinical tool. It should never be used for real medical decision-making.
- **No external test set** — all evaluation is on a held-out split of the same dataset, not a separate validation cohort from another hospital.

## 7. How to Reproduce

```bash
pip install -r requirements.txt
python data/download_data.py
python src/train_and_compare.py      # prints metrics, saves comparison CSV
python src/generate_visuals.py       # regenerates all figures in reports/figures/
```
