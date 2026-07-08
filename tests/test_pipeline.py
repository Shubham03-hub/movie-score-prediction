"""
tests/test_pipeline.py
Run with: pytest tests/ -v
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
import pytest

from preprocessing import load_raw, clean
from features import build_feature_matrix, TARGET


@pytest.fixture(scope="module")
def raw_df():
    return load_raw()


@pytest.fixture(scope="module")
def clean_df(raw_df):
    return clean(raw_df)


def test_raw_data_loads(raw_df):
    assert len(raw_df) > 0
    assert "Custom_Score" in raw_df.columns


def test_clean_no_missing_title_or_year(clean_df):
    assert clean_df["Title"].isna().sum() == 0
    assert clean_df["Year"].isna().sum() == 0


def test_clean_adds_engineered_columns(clean_df):
    for col in ["oscar_wins", "total_wins", "total_noms", "platform_count",
                "cast_size", "primary_genre", "film_age"]:
        assert col in clean_df.columns


def test_oscar_wins_non_negative(clean_df):
    assert (clean_df["oscar_wins"] >= 0).all()


def test_feature_matrix_shape(clean_df):
    X, y, df = build_feature_matrix(clean_df)
    assert len(X) == len(y) == len(clean_df)
    assert X.isna().sum().sum() == 0, "Feature matrix should not contain NaNs"


def test_target_not_in_features(clean_df):
    X, y, df = build_feature_matrix(clean_df)
    assert TARGET not in X.columns


def test_score_leakage_columns_excluded(clean_df):
    """Custom_Score is the mean of these 6 columns -- they must never be features."""
    X, y, df = build_feature_matrix(clean_df)
    leak_cols = ["IMDb_100", "Metacritic", "Critic_Rating_RT",
                 "Audience_Rating", "Letterboxd", "Google_Score"]
    for col in leak_cols:
        assert col not in X.columns, f"{col} would leak the target"


def test_custom_score_in_valid_range(clean_df):
    assert clean_df["Custom_Score"].between(0, 100).all()
