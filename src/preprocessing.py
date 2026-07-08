"""
preprocessing.py
Cleans the raw Top-500-Movies export into an analysis-ready table.

Design notes
------------
- Custom_Score is the mean of {IMDb_100, Metacritic, Critic_Rating_RT,
  Audience_Rating, Letterboxd, Google_Score}. Any model that predicts
  Custom_Score must NOT see those six columns, or it's just re-deriving
  an average (verified empirically: mean abs diff < 0.004 across the set).
- Awards text ("Won 3 Oscars. Another 30 wins & 19 nominations.") is parsed
  into oscar_wins / total_wins / total_nominations counts.
- Streaming_On is parsed into a platform count.
- Cast is parsed into a lead-actor count and kept as raw text for reference.
"""
import re
import numpy as np
import pandas as pd

RAW_PATH = "data/raw/movies_raw.csv"
OUT_PATH = "data/processed/movies_clean.csv"

SCORE_COMPONENTS = [
    "IMDb_100", "Metacritic", "Critic_Rating_RT",
    "Audience_Rating", "Letterboxd", "Google_Score",
]


def _parse_awards(text):
    """Extract oscar wins, total wins, total nominations from free text."""
    if pd.isna(text):
        return pd.Series({"oscar_wins": 0, "total_wins": 0, "total_noms": 0})

    oscar_wins = 0
    m = re.search(r"Won (\d+) Oscar", text)
    if m:
        oscar_wins = int(m.group(1))

    total_wins = oscar_wins
    m = re.search(r"(\d+) win", text)
    if m:
        total_wins = max(total_wins, int(m.group(1)))

    total_noms = 0
    m = re.search(r"(\d+) nomination", text)
    if m:
        total_noms = int(m.group(1))

    return pd.Series({
        "oscar_wins": oscar_wins,
        "total_wins": total_wins,
        "total_noms": total_noms,
    })


def _parse_streaming(text):
    if pd.isna(text) or not text.strip():
        return 0
    return len([p for p in text.split(",") if p.strip()])


def _parse_cast_size(text):
    if pd.isna(text):
        return 0
    return len([c for c in text.split(",") if c.strip()])


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Drop rows with no title/year (structurally broken rows)
    df = df.dropna(subset=["Title", "Year"]).reset_index(drop=True)

    # Awards parsed into numeric signal
    awards_parsed = df["Awards"].apply(_parse_awards)
    df = pd.concat([df, awards_parsed], axis=1)

    # Streaming platform count
    df["platform_count"] = df["Streaming_On"].apply(_parse_streaming)

    # Cast size (proxy for ensemble vs. small-cast films)
    df["cast_size"] = df["Cast"].apply(_parse_cast_size)

    # Primary genre + genre count
    df["genre_list"] = df["Genre"].fillna("").apply(
        lambda g: [x.strip() for x in g.split(",") if x.strip()]
    )
    df["primary_genre"] = df["genre_list"].apply(lambda g: g[0] if g else "Unknown")
    df["genre_count"] = df["genre_list"].apply(len)

    # Director: flag multi-director films, keep first director as categorical
    df["director_list"] = df["Director"].fillna("Unknown").apply(
        lambda d: [x.strip() for x in d.split(",") if x.strip()]
    )
    df["primary_director"] = df["director_list"].apply(lambda d: d[0] if d else "Unknown")
    df["multi_director"] = (df["director_list"].apply(len) > 1).astype(int)

    # Numeric fills for engagement columns (missing = low signal, not zero-quality)
    for col in ["Audience_Reviews", "Letterboxd_Votes", "Google_Score"]:
        df[col] = df[col].fillna(df[col].median())

    # Has-review-count-at-all flags (useful, cheap features)
    df["has_metacritic"] = df["Metacritic"].notna().astype(int)
    df["has_audience_rating"] = df["Audience_Rating"].notna().astype(int)

    # Age of film relative to dataset's newest entry
    df["film_age"] = df["Year"].max() - df["Year"]

    # Log-scale vote/review counts (heavily right-skewed)
    for col in ["IMDb_Votes", "Critic_Reviews", "Audience_Reviews", "Letterboxd_Votes"]:
        df[f"log_{col}"] = np.log1p(df[col])

    return df


def run():
    df = load_raw()
    clean_df = clean(df)
    clean_df.to_csv(OUT_PATH, index=False)
    print(f"Cleaned {len(clean_df)} rows -> {OUT_PATH}")
    return clean_df


if __name__ == "__main__":
    run()
