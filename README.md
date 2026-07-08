# Top 500 Movies — Score Analysis & Prediction

An end-to-end data science project analyzing 449 critically-and-commercially
acclaimed films and predicting their combined critic/audience score from
metadata alone.

## Business Question

`Custom_Score` (each film's combined critic + audience rating, 0–100) is a
**derived metric**: it's literally the average of IMDb, Metacritic, Rotten
Tomatoes critics, RT audience, Letterboxd, and a Google aggregate score.
Predicting it *from those six columns* would be trivial and useless — you'd
just be re-deriving an average.

The interesting question is: **can we predict how well a film will be
received using only metadata that's known before (or independent of) the
review aggregation itself** — release year, genre, cast size, director,
awards haul, and review/vote *volume*? That's what this project models.

## Results Summary

| Model | Test R² | Test MAE | 5-fold CV R² |
|---|---|---|---|
| **Linear Regression (best)** | **0.336** | **2.06 pts** | 0.235 ± 0.146 |
| Random Forest | 0.305 | 2.06 pts | 0.258 ± 0.145 |
| Gradient Boosting | 0.242 | 2.07 pts | 0.185 ± 0.194 |

Read honestly: metadata explains roughly a third of the variance in combined
score, with a typical prediction error of ~2 points on a scale that spans
roughly 77–94 in this top-tier dataset. That's a realistic, non-inflated
result — this is a curated "best of" list, so scores are compressed into a
narrow high band, which caps how much any model can explain. The strongest
signals were **review/vote volume** (log IMDb votes, log audience reviews)
and **award traction** (total wins, total nominations) — see
`reports/figures/10_feature_importance.png`.

## Project Structure

```
movie_score_project/
├── data/
│   ├── raw/                  # original CSV as uploaded
│   └── processed/            # cleaned, feature-ready CSV
├── notebooks/
│   └── eda.py                # exploratory analysis -> reports/figures/
├── src/
│   ├── preprocessing.py      # cleaning, awards parsing, feature derivation
│   ├── features.py           # model-ready feature matrix (leakage-safe)
│   ├── train.py               # trains & compares 3 models, saves best
│   └── evaluate.py            # diagnostic plots for the chosen model
├── models/
│   ├── best_model.pkl
│   └── feature_columns.pkl
├── reports/
│   ├── figures/               # 10 PNG charts (EDA + model diagnostics)
│   ├── eda_summary.json
│   ├── model_comparison.json
│   └── feature_importance.csv
├── dashboard/
│   └── app.py                 # Streamlit app: explore / lookup / predict
├── tests/
│   └── test_pipeline.py       # 8 tests incl. an explicit anti-leakage check
├── main.py                    # runs the whole pipeline end-to-end
└── requirements.txt
```

## Running It

```bash
pip install -r requirements.txt

# Run the full pipeline (preprocessing -> EDA -> training -> evaluation)
python main.py

# Launch the interactive dashboard
streamlit run dashboard/app.py

# Run tests
pytest tests/ -v
```

## Key Design Decisions

- **Leakage guard**: `Custom_Score`'s six source columns are permanently
  excluded from the feature set. `tests/test_pipeline.py` enforces this with
  an explicit assertion, not just a comment.
- **Awards parsing**: free-text like *"Won 3 Oscars. Another 30 wins & 19
  nominations."* is regex-parsed into `oscar_wins`, `total_wins`,
  `total_noms` — numeric signal a model can actually use.
- **Director bucketing**: 278 unique directors across 449 films means most
  directors appear once. Only the top 15 most-frequent are kept as their own
  category; everyone else is bucketed as `Other` to avoid the model
  memorizing single-film directors.
- **Log-scaling vote/review counts**: raw vote counts are heavily
  right-skewed (a handful of blockbusters have millions of votes); log1p
  transforms keep these features useful instead of letting a few outliers
  dominate.
- **Small-N humility**: with 449 rows and 76 features, the model comparison
  favored a regularized linear model over tree ensembles — the CV error bars
  (±0.15–0.19 R²) are reported explicitly so the numbers aren't
  over-interpreted.

## Dashboard

Three tabs:
1. **Explore** — filter by genre/year, see score distributions, decade
   trends, and genre averages; download filtered results as CSV.
2. **Film Lookup** — full detail view for any of the 449 films.
3. **Score Predictor** — enter hypothetical film metadata and get a
   predicted combined score from the trained model, with the model's honest
   test-set accuracy shown alongside the prediction.

## Limitations

- This is a "best of" list (scores cluster ~77–94), so the target has low
  variance — that mechanically limits achievable R².
- 449 rows is small for 76 one-hot-encoded features; results should be read
  as directional, not production-grade.
- No true held-out temporal split — a newer film's era isn't excluded from
  training, so there's a mild risk of era-specific overfitting.

## Author
# Shubham Panchal
Data Analytics | Data Science | AI and Machine Learning | Business Intelligence
LinkedIn: https://linkedin.com/in/shubham-panchal-a100282a8
