"""
dashboard/app.py
Streamlit dashboard for the Top-500 Movies project.

Run:  streamlit run dashboard/app.py
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

from features import build_feature_matrix, NUMERIC_FEATURES, CATEGORICAL_FEATURES

st.set_page_config(page_title="Top 500 Movies — Score Explorer", layout="wide")

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "movies_clean.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "best_model.pkl")
FEATCOLS_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "feature_columns.pkl")
REPORT_PATH = os.path.join(os.path.dirname(__file__), "..", "reports", "model_comparison.json")


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    feature_cols = joblib.load(FEATCOLS_PATH)
    return model, feature_cols


df = load_data()

st.title("🎬 Top 500 Movies — Score Explorer & Predictor")
st.caption("Combined critics + audience score analysis across 449 highly-rated films.")

# ---------------- KPI cards ----------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Films", len(df))
c2.metric("Avg. Combined Score", f"{df['Custom_Score'].mean():.1f}")
c3.metric("Year Range", f"{int(df['Year'].min())}–{int(df['Year'].max())}")
c4.metric("Genres Represented", df["primary_genre"].nunique())

st.divider()

tab1, tab2, tab3 = st.tabs(["📊 Explore", "🔍 Film Lookup", "🤖 Score Predictor"])

# ---------------- Tab 1: Explore ----------------
with tab1:
    colf1, colf2 = st.columns(2)
    genres = sorted(df["primary_genre"].unique())
    selected_genres = colf1.multiselect("Filter by genre", genres, default=[])
    year_range = colf2.slider("Year range", int(df["Year"].min()), int(df["Year"].max()),
                               (int(df["Year"].min()), int(df["Year"].max())))

    filtered = df[(df["Year"] >= year_range[0]) & (df["Year"] <= year_range[1])]
    if selected_genres:
        filtered = filtered[filtered["primary_genre"].isin(selected_genres)]

    st.write(f"**{len(filtered)} films** match your filters")

    left, right = st.columns(2)
    with left:
        fig = px.histogram(filtered, x="Custom_Score", nbins=25, title="Score Distribution")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        decade_avg = filtered.assign(decade=(filtered["Year"] // 10) * 10).groupby("decade")["Custom_Score"].mean().reset_index()
        fig2 = px.line(decade_avg, x="decade", y="Custom_Score", markers=True, title="Average Score by Decade")
        st.plotly_chart(fig2, use_container_width=True)

    genre_avg = filtered.groupby("primary_genre")["Custom_Score"].agg(["mean", "count"]).reset_index()
    genre_avg = genre_avg[genre_avg["count"] >= 3].sort_values("mean", ascending=False)
    fig3 = px.bar(genre_avg, x="mean", y="primary_genre", orientation="h",
                   title="Average Score by Genre (min. 3 films)", labels={"mean": "Avg Custom_Score", "primary_genre": "Genre"})
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Top films (filtered)")
    show_cols = ["Rank", "Title", "Year", "Genre", "Director", "Custom_Score", "IMDb_10", "Metacritic"]
    st.dataframe(filtered[show_cols].sort_values("Custom_Score", ascending=False).reset_index(drop=True), use_container_width=True)

    csv = filtered[show_cols].to_csv(index=False).encode("utf-8")
    st.download_button("⬇ Download filtered results (CSV)", csv, "filtered_movies.csv", "text/csv")

# ---------------- Tab 2: Film lookup ----------------
with tab2:
    title_choice = st.selectbox("Pick a film", sorted(df["Title"].unique()))
    row = df[df["Title"] == title_choice].iloc[0]

    st.subheader(f"{row['Title']} ({int(row['Year'])})")
    st.write(row["Plot"])

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Combined Score", f"{row['Custom_Score']:.1f}")
    m2.metric("IMDb", f"{row['IMDb_10']}/10")
    m3.metric("Metacritic", f"{row['Metacritic'] if pd.notna(row['Metacritic']) else '—'}")
    m4.metric("RT Critics", f"{row['Critic_Rating_RT']}%" if pd.notna(row["Critic_Rating_RT"]) else "—")
    m5.metric("Audience", f"{row['Audience_Rating']}%" if pd.notna(row["Audience_Rating"]) else "—")

    st.write(f"**Director:** {row['Director']}  |  **Cast:** {row['Cast']}")
    st.write(f"**Awards:** {row['Awards'] if pd.notna(row['Awards']) else 'N/A'}")
    st.write(f"**Streaming on:** {row['Streaming_On'] if pd.notna(row['Streaming_On']) else 'N/A'}")

# ---------------- Tab 3: Predictor ----------------
with tab3:
    st.write("Predicts the **combined score** a film *would likely receive* based only on "
             "release-year, genre, cast size, awards and review-volume metadata — "
             "not from the underlying rating sources themselves.")

    model, feature_cols = load_model()

    if os.path.exists(REPORT_PATH):
        with open(REPORT_PATH) as f:
            report = json.load(f)
        st.caption(f"Model in use: **{report['best_model']}** "
                    f"(test R² = {report['results'][report['best_model']]['R2']}, "
                    f"MAE = {report['results'][report['best_model']]['MAE']} points)")

    colA, colB, colC = st.columns(3)
    year = colA.number_input("Release year", min_value=1900, max_value=2030, value=2020)
    genre = colB.selectbox("Primary genre", sorted(df["primary_genre"].unique()))
    genre_count = colC.slider("Number of genres tagged", 1, 4, 2)

    colD, colE, colF = st.columns(3)
    cast_size = colD.slider("Cast size", 1, 10, 4)
    platform_count = colE.slider("Streaming platforms available on", 0, 8, 3)
    oscar_wins = colF.slider("Oscar wins", 0, 10, 0)

    colG, colH = st.columns(2)
    total_wins = colG.slider("Total award wins", 0, 100, 5)
    total_noms = colH.slider("Total award nominations", 0, 100, 5)

    colI, colJ = st.columns(2)
    imdb_votes = colI.number_input("IMDb vote count", min_value=0, value=200000, step=10000)
    critic_reviews = colJ.number_input("Critic review count", min_value=0, value=80, step=10)

    if st.button("Predict combined score", type="primary"):
        row = {c: 0 for c in feature_cols}
        row["Year"] = year
        row["film_age"] = int(df["Year"].max()) - year
        row["genre_count"] = genre_count
        row["cast_size"] = cast_size
        row["platform_count"] = platform_count
        row["oscar_wins"] = oscar_wins
        row["total_wins"] = max(total_wins, oscar_wins)
        row["total_noms"] = total_noms
        row["multi_director"] = 0
        row["has_metacritic"] = 1
        row["has_audience_rating"] = 1
        row["log_IMDb_Votes"] = np.log1p(imdb_votes)
        row["log_Critic_Reviews"] = np.log1p(critic_reviews)
        row["log_Audience_Reviews"] = np.log1p(df["Audience_Reviews"].median())
        row["log_Letterboxd_Votes"] = np.log1p(df["Letterboxd_Votes"].median())

        genre_col = f"primary_genre_{genre}"
        if genre_col in row:
            row[genre_col] = 1
        lang_col = "Language_en"
        if lang_col in row:
            row[lang_col] = 1
        director_col = "director_bucket_Other"
        if director_col in row:
            row[director_col] = 1

        X_input = pd.DataFrame([row])[feature_cols]
        pred = model.predict(X_input)[0]
        st.success(f"Predicted combined score: **{pred:.1f} / 100**")
