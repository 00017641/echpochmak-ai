# Echpochmak AI

**Predicting Dota 2 match winners from the hero draft, and recommending the best next pick.**

Coursework project for *6COSC017C-n Machine Learning and Data Analytics* (CW1).
Echpochmak AI is a draft-analytics concept for the broadcast of the Uzbekistan Esport Championship: while the
captains pick and ban, it shows which team the draft favours, the best pick for the team on the clock, and each
team's win probability once the draft is locked. It reads every draft from three angles: **Meta**,
**Counterpicks** and **Synergy**.

- **Live app:** https://echpochmak-ai-dota2-predictor-tatarskie-fokusi.streamlit.app/
- **Notebook:** [`dota2_match_prediction.ipynb`](dota2_match_prediction.ipynb), the complete analysis from data download to the final model

> Independent student concept. Not affiliated with or endorsed by the championship organisers.
> Dota 2 is a trademark of Valve Corporation.

---

## Results (test set, 20,794 matches)

| Model | Accuracy | ROC-AUC | Log-loss |
|---|---|---|---|
| **Logistic Regression (final)** | **56.5 %** | **0.591** | **0.680** |
| Random Forest | 56.4 % | 0.588 | 0.681 |
| LightGBM | 56.3 % | 0.587 | 0.682 |
| Baseline: stronger heroes | 55.8 % | 0.581 | 0.683 |
| Baseline: majority class | 50.7 % | 0.500 | 0.693 |

The draft gives a real but limited edge: most of a match is decided by the players. Teams whose real pick was in
the top quarter of the model's recommendations won 54.6 % of their matches, against 46.2 % for the bottom quarter.

## Data

Downloaded from the free [OpenDota API](https://docs.opendota.com) (no API key needed):

| Source | Endpoint | Content |
|---|---|---|
| Matches | `https://api.opendota.com/api/explorer` (table `public_matches`) | 150,000 ranked All Pick matches: result, rank, duration and both teams' heroes |
| Heroes | `https://api.opendota.com/api/heroStats` | 127 heroes: roles, attributes, base stats |

Both files are included in [`data/`](data), so the notebook runs without calling the API. Delete them to
download fresh data. After cleaning (abandoned games, Herald and Guardian removed) 138,626 matches are used.

## Project structure

```
dota2_match_prediction.ipynb   analysis notebook: data, EDA, preparation, models, evaluation, recommender
draft_features.py              feature engineering (written by the notebook, used by the app)
draft_assistant.py             win prediction and pick recommendations (written by the notebook)
angles.py                      Meta / Counterpicks / Synergy breakdown of a prediction
data/                          downloaded matches and hero table
artifacts/                     trained model, fitted featurizer, metrics and test predictions
Home.py, pages/                Streamlit app (7 pages)
app_utils.py, theme.py         shared app code and visual style
assets/                        logo and favicon
requirements.txt               direct dependencies (pinned)
requirements.lock              every dependency with exact versions and hashes (Linux, Python 3.12)
Dockerfile                     container for the app
```

## Setup

Requires **Python 3.12**.

```bash
git clone https://github.com/00017641/echpochmak-ai.git
cd echpochmak-ai
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

For an exact, reproducible environment on Linux use the lock file instead:

```bash
pip install -r requirements.lock
```

## Run the notebook

```bash
jupyter notebook dota2_match_prediction.ipynb
```

Run all cells (about 7 minutes). The notebook loads the cached data, rebuilds the features, trains and evaluates
all models, and saves the final model to `artifacts/`. Results are reproducible because the data is cached and
every random step uses a fixed seed (42).

## Run the app

```bash
streamlit run Home.py
```

Then open http://localhost:8501. Pages:

| Page | What it does |
|---|---|
| Home | overview, the three angles, headline results |
| Draft Desk | broadcast screen for a live Captains Mode draft: advantage bar, recommended picks and bans, final projection |
| Pick Assistant | step-by-step pick advice for players, plus a full match predictor |
| Data Explorer | interactive dashboard of the matches, heroes, matchups and correlations |
| Preprocessing | cleaning, smoothing, feature engineering, scaling and split choices |
| Model Training | train any of the three models with your own hyperparameters |
| Evaluation | test-set metrics, ROC, calibration, confusion matrix, results by rank |

## Run with Docker

```bash
docker build -t echpochmak-ai .
docker run -p 8501:8501 echpochmak-ai
```

## Licence

Code: [MIT](LICENSE). Match data comes from OpenDota, which collects public match data from Valve's Steam Web API;
it contains no personal information.
