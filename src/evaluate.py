"""
evaluate.py
Loads the trained best model and produces diagnostic plots:
predicted vs actual, residual distribution, and feature importance.
"""
import sys, os
sys.path.append(os.path.dirname(__file__))

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

from features import build_feature_matrix

FIG_DIR = "reports/figures"
RANDOM_STATE = 42


def run():
    X, y, df = build_feature_matrix()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    model = joblib.load("models/best_model.pkl")
    preds = model.predict(X_test)
    residuals = y_test.values - preds

    os.makedirs(FIG_DIR, exist_ok=True)

    # Predicted vs actual
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, preds, alpha=0.6, color="#4C72B0")
    lims = [y.min() - 1, y.max() + 1]
    plt.plot(lims, lims, "--", color="gray")
    plt.xlabel("Actual Custom_Score")
    plt.ylabel("Predicted Custom_Score")
    plt.title("Predicted vs. Actual (Held-out Test Set)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/08_predicted_vs_actual.png")
    plt.close()

    # Residual distribution
    plt.figure(figsize=(7, 4.5))
    sns.histplot(residuals, bins=25, kde=True, color="#c44e52")
    plt.axvline(0, color="black", linestyle="--")
    plt.title("Residual Distribution (Actual - Predicted)")
    plt.xlabel("Residual")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/09_residuals.png")
    plt.close()

    # Feature importance (if available)
    if os.path.exists("reports/feature_importance.csv"):
        imp = pd.read_csv("reports/feature_importance.csv", index_col=0).head(15)
        plt.figure(figsize=(8, 6))
        sns.barplot(x=imp["importance"], y=imp.index, hue=imp.index, palette="mako", legend=False)
        plt.title("Top 15 Feature Importances / Coefficients")
        plt.tight_layout()
        plt.savefig(f"{FIG_DIR}/10_feature_importance.png")
        plt.close()

    print("Evaluation plots saved to reports/figures/")


if __name__ == "__main__":
    run()
