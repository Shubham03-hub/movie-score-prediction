"""
eda.py
Generates the core exploratory analysis figures for the movies dataset.
Run from project root: python notebooks/eda.py
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

FIG_DIR = "reports/figures"
df = pd.read_csv("data/processed/movies_clean.csv")
os.makedirs(FIG_DIR, exist_ok=True)

# 1. Distribution of Custom_Score
plt.figure(figsize=(7, 4.5))
sns.histplot(df["Custom_Score"], bins=30, kde=True, color="#4C72B0")
plt.title("Distribution of Combined Score (Custom_Score)")
plt.xlabel("Custom_Score")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/01_score_distribution.png")
plt.close()

# 2. Films per decade + average score per decade
df["decade"] = (df["Year"] // 10) * 10
decade_stats = df.groupby("decade").agg(count=("Title", "size"), avg_score=("Custom_Score", "mean")).reset_index()
fig, ax1 = plt.subplots(figsize=(9, 4.5))
ax1.bar(decade_stats["decade"], decade_stats["count"], width=7, color="#8fbcd4", label="Film count")
ax1.set_ylabel("Number of films")
ax1.set_xlabel("Decade")
ax2 = ax1.twinx()
ax2.plot(decade_stats["decade"], decade_stats["avg_score"], color="#c44e52", marker="o", label="Avg score")
ax2.set_ylabel("Average Custom_Score")
plt.title("Top-500 Films by Decade: Volume vs. Average Score")
fig.tight_layout()
plt.savefig(f"{FIG_DIR}/02_films_by_decade.png")
plt.close()

# 3. Top genres by frequency
genre_counts = df["primary_genre"].value_counts().head(12)
plt.figure(figsize=(8, 5))
sns.barplot(x=genre_counts.values, y=genre_counts.index, hue=genre_counts.index,
            palette="viridis", legend=False)
plt.title("Most Common Primary Genres")
plt.xlabel("Number of films")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/03_top_genres.png")
plt.close()

# 4. Score by genre (boxplot, top 10 genres)
top10 = df["primary_genre"].value_counts().head(10).index
plt.figure(figsize=(9, 5))
order = df[df["primary_genre"].isin(top10)].groupby("primary_genre")["Custom_Score"].median().sort_values(ascending=False).index
sns.boxplot(data=df[df["primary_genre"].isin(top10)], x="Custom_Score", y="primary_genre", order=order, palette="coolwarm", hue="primary_genre", legend=False)
plt.title("Custom_Score Spread by Primary Genre (Top 10 by Volume)")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/04_score_by_genre.png")
plt.close()

# 5. Correlation heatmap of numeric rating sources
score_cols = ["IMDb_100", "Metacritic", "Critic_Rating_RT", "Audience_Rating", "Letterboxd", "Google_Score", "Custom_Score"]
plt.figure(figsize=(7, 6))
sns.heatmap(df[score_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=0, vmax=1)
plt.title("Correlation Between Rating Sources")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/05_rating_correlation.png")
plt.close()

# 6. Votes (log) vs score
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="log_IMDb_Votes", y="Custom_Score", alpha=0.6, color="#55a868")
plt.title("IMDb Vote Volume (log) vs Combined Score")
plt.xlabel("log(1 + IMDb Votes)")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/06_votes_vs_score.png")
plt.close()

# 7. Awards impact
plt.figure(figsize=(7, 5))
df["won_oscar"] = (df["oscar_wins"] > 0).map({True: "Won >=1 Oscar", False: "No Oscar win"})
sns.boxplot(data=df, x="won_oscar", y="Custom_Score", hue="won_oscar", palette="Set2", legend=False)
plt.title("Oscar Wins vs Combined Score")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/07_oscar_impact.png")
plt.close()

# Summary stats dump
summary = {
    "n_films": int(len(df)),
    "year_range": [int(df["Year"].min()), int(df["Year"].max())],
    "avg_score": round(float(df["Custom_Score"].mean()), 2),
    "median_score": round(float(df["Custom_Score"].median()), 2),
    "n_genres": int(df["primary_genre"].nunique()),
    "n_directors": int(df["primary_director"].nunique()),
    "pct_with_oscar_win": round(float((df["oscar_wins"] > 0).mean()) * 100, 1),
    "top_genre": df["primary_genre"].value_counts().idxmax(),
    "top_director_by_count": df["primary_director"].value_counts().idxmax(),
}
import json
with open("reports/eda_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("EDA complete. Figures saved to reports/figures/, summary to reports/eda_summary.json")
print(json.dumps(summary, indent=2))
