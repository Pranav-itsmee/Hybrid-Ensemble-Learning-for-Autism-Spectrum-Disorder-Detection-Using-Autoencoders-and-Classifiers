# Hybrid Ensemble Learning for Autism Spectrum Disorder Detection Using Autoencoders and Classifiers

A machine learning pipeline that predicts Autism Spectrum Disorder (ASD) screening outcomes from the [Autism Screening Adult dataset](https://www.kaggle.com/datasets/faizunnabi/autism-screening), using anomaly-based outlier filtering combined with a hybrid ensemble classifier.

## Overview

The notebook (`Autism_Notebook.ipynb`) implements the following pipeline:

1. **Data loading & preprocessing**
   - Loads `screening.csv` (704 records, 21 features: AQ-10 screening scores `A1_Score`–`A10_Score`, demographic fields, and the `Class/ASD` target).
   - Drops missing values.
   - Encodes categorical features (`age`, `gender`, `ethnicity`, `jundice`, `austim`, `contry_of_res`, `used_app_before`, `age_desc`, `relation`) with `OneHotEncoder` and scales the numeric `result` score with `StandardScaler` via a `ColumnTransformer`.

2. **Outlier filtering**
   - A `OneClassSVM` (RBF kernel) is fit on the encoded feature space to flag and remove outlier samples before training, improving the quality of the training data seen by the classifiers.

3. **Hybrid ensemble classifier**
   - A hard-voting `VotingClassifier` combining:
     - **MLPClassifier** — a deep multi-layer perceptron (hidden layers: 100 → 200 → 300 → 200 → 100) with an inverse-scaling learning rate.
     - **XGBClassifier** — a gradient-boosted tree ensemble (1000 estimators).

4. **Evaluation**
   - Train/test split (80/20).
   - Metrics: accuracy, precision/recall/F1 (per class), confusion matrix, ROC curve/AUC, Matthews Correlation Coefficient (MCC), and Cohen's Kappa.
   - Visualizations built with `seaborn` / `matplotlib` (confusion matrix heatmap, ROC curve, per-class metric trends, MCC & Kappa bar chart).

## Tech Stack

- Python, Jupyter Notebook
- `pandas`, `numpy`
- `scikit-learn` (preprocessing, `OneClassSVM`, `MLPClassifier`, `VotingClassifier`, metrics)
- `xgboost`
- `seaborn`, `matplotlib`

## Getting Started

### Prerequisites

```bash
pip install pandas numpy scikit-learn xgboost seaborn matplotlib jupyter
```

### Dataset

The notebook expects a `screening.csv` file (originally loaded from `/content/screening.csv`, a Google Colab path). To run locally:

1. Download the Autism Screening dataset (e.g. from Kaggle).
2. Place `screening.csv` in the project directory.
3. Update the `pd.read_csv(...)` path in the first data-loading cell if needed.

### Running

Open `Autism_Notebook.ipynb` in Jupyter, JupyterLab, VS Code, or Google Colab and run the cells in order.

## Results

On the held-out test split, the hybrid ensemble (MLP + XGBoost) achieves strong classification performance across accuracy, precision/recall/F1, MCC, and Cohen's Kappa — see the notebook outputs for exact figures on your run (results can vary with the train/test split and outlier filtering).

## Project Structure

```
.
├── Autism_Notebook.ipynb   # Full data pipeline, model training, and evaluation
└── README.md
```

## License

No license specified yet.
