
# ❤️ Heart Attack Risk Predictor

A from-scratch implementation of **Logistic Regression** (Batch GD, Stochastic GD, and Mini-batch GD) benchmarked against **scikit-learn**, applied to real clinical data to predict heart disease / heart attack risk.

This project is part of a 10-project ML portfolio series, each pairing a core ML algorithm implemented from mathematical first principles with a real-world dataset and an sklearn comparison.

## 📌 Project Highlights

- ✅ Logistic Regression derived and implemented from scratch (NumPy only) — sigmoid, binary cross-entropy loss, gradients
- ✅ **Three optimizers implemented and compared:** Batch Gradient Descent, Stochastic Gradient Descent, Mini-batch Gradient Descent
- ✅ All from-scratch metrics (accuracy, precision, recall, F1, ROC-AUC) validated against `sklearn.metrics` to machine precision
- ✅ Real UCI Cleveland Heart Disease dataset (303 patients, 13 clinical features)
- ✅ Full EDA with correlation analysis, distribution plots, boxplots
- ✅ 3D decision surface visualization
- ✅ Honest results: from-scratch GD/Mini-batch match sklearn's accuracy/precision/recall/F1 **exactly**

## 📊 Results Summary

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (GD, scratch) | 78.7% | 76.3% | 87.9% | 81.7% | 0.871 |
| Logistic Regression (SGD, scratch) | 77.0% | 75.7% | 84.8% | 80.0% | 0.851 |
| Logistic Regression (Mini-batch, scratch) | 78.7% | 76.3% | 87.9% | 81.7% | 0.871 |
| Logistic Regression (sklearn) | 78.7% | 76.3% | 87.9% | 81.7% | 0.865 |

📄 Full report with all charts: [`reports/report.md`](reports/report.md)

## 🗂️ Project Structure

```
heart-attack-risk-predictor/
├── data/
│   ├── download_data.py        # reproducible dataset download script
│   ├── heart.csv                # UCI Cleveland Heart Disease dataset (303 patients)
│   └── DATA_DICTIONARY.md       # column definitions
├── src/
│   ├── preprocessing.py         # loading, splitting, from-scratch StandardScaler
│   ├── logistic_regression_scratch.py  # the core from-scratch model (GD/SGD/Mini-batch)
│   ├── evaluate.py              # from-scratch metrics (accuracy, precision, recall, F1, ROC-AUC)
│   ├── train_and_compare.py     # main experiment: from-scratch vs sklearn
│   └── generate_visuals.py      # generates all charts in reports/figures/
├── notebooks/                    # (optional) exploratory notebooks
├── reports/
│   ├── report.md                # full detailed report with embedded charts
│   ├── model_comparison_results.csv
│   └── figures/                  # all PNG charts (EDA, loss curves, ROC, 3D plot, etc.)
├── requirements.txt
└── README.md
```

## 🚀 Quickstart

```bash
git clone https://github.com/<your-username>/heart-attack-risk-predictor.git
cd heart-attack-risk-predictor

pip install -r requirements.txt

python data/download_data.py          # downloads the dataset
python src/train_and_compare.py       # trains all 4 models, prints + saves metrics
python src/generate_visuals.py        # regenerates all charts
```

## 🧠 The Math (short version)

Logistic Regression models `P(y=1|x) = sigmoid(w·x + b)`, trained by minimizing binary cross-entropy loss via gradient descent:

```
dJ/dw = (1/m) · Xᵗ·(p − y)
dJ/db = (1/m) · Σ(p − y)
```

Full derivation and explanation is in the docstring of [`src/logistic_regression_scratch.py`](src/logistic_regression_scratch.py) and in the [report](reports/report.md).

## 📁 Dataset

UCI Machine Learning Repository — Heart Disease Data Set (Cleveland subset). 303 patients, 13 clinical features (age, chest pain type, blood pressure, cholesterol, max heart rate, etc.), binary target (presence/absence of heart disease). See [`data/DATA_DICTIONARY.md`](data/DATA_DICTIONARY.md) for full column definitions.

## ⚠️ Disclaimer

This is an educational/portfolio project. It is **not a validated medical device** and must not be used for real clinical decision-making.

## 📜 License

MIT
