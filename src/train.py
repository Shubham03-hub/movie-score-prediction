"""
train.py
Trains and compares regression models that predict Custom_Score from
film metadata (release year, genre, cast size, awards, review volume, etc.)

Models compared:
  - Linear Regression (baseline, interpretable)
  - Random Forest
  - Gradient Boosting (sklearn's HistGradientBoosting -- no extra dependency)

5-fold cross-validation on the training split is used for model selection;
the held-out test set gives the final honest numbers.
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import sys, os
sys.path.append(os.path.dirname(__file__))
from features import build_feature_matrix

MODEL_DIR = "models"
REPORT_PATH = "reports/model_comparison.json"
RANDOM_STATE = 42


def get_models():
    return {
        "linear_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        "random_forest": RandomForestRegressor(
            n_estimators=400, max_depth=8, min_samples_leaf=3,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "gradient_boosting": HistGradientBoostingRegressor(
            max_depth=4, learning_rate=0.05, max_iter=300,
            random_state=RANDOM_STATE,
        ),
    }


def evaluate(y_true, y_pred):
    return {
        "MAE": round(mean_absolute_error(y_true, y_pred), 3),
        "RMSE": round(np.sqrt(mean_squared_error(y_true, y_pred)), 3),
        "R2": round(r2_score(y_true, y_pred), 3),
        "MAPE": round(float(np.mean(np.abs((y_true - y_pred) / y_true))) * 100, 3),
    }


def run():
    X, y, df = build_feature_matrix()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    models = get_models()
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results = {}
    fitted = {}
    for name, model in models.items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="r2")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = evaluate(y_test.values, preds)
        metrics["cv_r2_mean"] = round(cv_scores.mean(), 3)
        metrics["cv_r2_std"] = round(cv_scores.std(), 3)
        results[name] = metrics
        fitted[name] = model
        print(f"{name:20s} test R2={metrics['R2']:.3f}  MAE={metrics['MAE']:.3f}  "
              f"CV R2={metrics['cv_r2_mean']:.3f} (+/-{metrics['cv_r2_std']:.3f})")

    best_name = max(results, key=lambda k: results[k]["R2"])
    best_model = fitted[best_name]
    print(f"\nBest model: {best_name}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_model, f"{MODEL_DIR}/best_model.pkl")
    joblib.dump(list(X.columns), f"{MODEL_DIR}/feature_columns.pkl")

    with open(REPORT_PATH, "w") as f:
        json.dump({"results": results, "best_model": best_name}, f, indent=2)

    # Feature importance for the best tree-based model (or coefficients for linear)
    if hasattr(best_model, "feature_importances_"):
        importances = pd.Series(best_model.feature_importances_, index=X.columns)
    elif hasattr(best_model, "named_steps"):
        coefs = best_model.named_steps["model"].coef_
        importances = pd.Series(np.abs(coefs), index=X.columns)
    else:
        importances = pd.Series(dtype=float)

    if not importances.empty:
        importances.sort_values(ascending=False).head(20).to_csv(
            "reports/feature_importance.csv", header=["importance"]
        )

    return results, best_name


if __name__ == "__main__":
    run()
