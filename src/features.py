"""
features.py
Builds the model-ready feature matrix (X) and target (y) from the cleaned data.

Target: Custom_Score (combined critics + audience score, 0-100 scale)
Features: ONLY metadata that is not algebraically part of Custom_Score.
This keeps the modeling problem honest -- we're predicting quality
perception from film metadata, not re-deriving an average.
"""
import numpy as np
import pandas as pd

CLEAN_PATH = "data/processed/movies_clean.csv"

TARGET = "Custom_Score"

NUMERIC_FEATURES = [
    "Year", "film_age", "genre_count", "cast_size", "platform_count",
    "oscar_wins", "total_wins", "total_noms", "multi_director",
    "has_metacritic", "has_audience_rating",
    "log_IMDb_Votes", "log_Critic_Reviews", "log_Audience_Reviews", "log_Letterboxd_Votes",
]

CATEGORICAL_FEATURES = ["primary_genre", "Language"]

# Directors with too few films in a 449-row set can't generalize; bucket the rest as "Other"
TOP_N_DIRECTORS = 15


def _bucket_director(df: pd.DataFrame) -> pd.Series:
    top_directors = df["primary_director"].value_counts().head(TOP_N_DIRECTORS).index
    return df["primary_director"].where(df["primary_director"].isin(top_directors), "Other")


def build_feature_matrix(df: pd.DataFrame = None):
    if df is None:
        df = pd.read_csv(CLEAN_PATH)

    df = df.copy()
    df["director_bucket"] = _bucket_director(df)

    cat_cols = CATEGORICAL_FEATURES + ["director_bucket"]
    X_numeric = df[NUMERIC_FEATURES].copy()
    X_categorical = pd.get_dummies(df[cat_cols], prefix=cat_cols, dummy_na=False)

    X = pd.concat([X_numeric, X_categorical], axis=1)
    y = df[TARGET].copy()

    return X, y, df


if __name__ == "__main__":
    X, y, df = build_feature_matrix()
    print(f"Feature matrix: {X.shape[0]} rows x {X.shape[1]} columns")
    print(f"Target range: {y.min():.1f} - {y.max():.1f}, mean {y.mean():.1f}")
