# 🏋️ Gym Workout Progress Analyzer

An AI-powered mini project that analyzes gym workout data and tracks personal
fitness progress.

**Tech stack:** Streamlit (front end) · Python (back end) · Linear Regression
/ Scikit-learn (ML) · SQLite (database) · Pandas & NumPy (data processing) ·
Matplotlib (visualization)

## What it does

1. **Dataset Overview** — explore the Gym Members Exercise dataset (973
   sessions): calories by workout type, duration vs calories, experience
   level distribution.
2. **Calorie Predictor** — a Linear Regression model predicts calories
   burned from your age, weight, height, heart rate, duration, and workout
   type.
3. **Log a Workout** — save your own workout sessions to a local SQLite
   database.
4. **My Progress** — view your weight trend (with a fitted trend line),
   calories burned per session, and full workout history.

## Project structure

```
gym_analyzer/
├── app.py                  # Main Streamlit app
├── db.py                   # SQLite helper functions
├── train_model.py          # Trains & saves the Linear Regression model
├── generate_dataset.py     # Generates the sample dataset (run once)
├── requirements.txt
├── data/
│   └── gym_members_exercise_tracking.csv
└── model/
    └── calorie_model.pkl   # Saved trained model (created by train_model.py)
```

## Run it locally

```bash
pip install -r requirements.txt

# 1. Generate the dataset (skip this if you drop in the real Kaggle CSV instead)
python generate_dataset.py

# 2. Train the model
python train_model.py

# 3. Launch the app
streamlit run app.py
```

## Using the real Kaggle dataset instead

This project ships with a synthetic dataset (`generate_dataset.py`) that
mirrors the real **Gym Members Exercise Dataset** on Kaggle, column for
column, so it works offline. If you'd rather use the real one:

1. Download `gym_members_exercise_tracking.csv` from Kaggle.
2. Place it in `data/`, overwriting the synthetic file.
3. Re-run `python train_model.py`.

## Deploying to Streamlit Community Cloud

1. Push this whole folder to a **public GitHub repo** (make sure
   `data/gym_members_exercise_tracking.csv` and `model/calorie_model.pkl`
   are committed — don't `.gitignore` them).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with
   GitHub.
3. Click **New app** → pick your repo/branch → set **Main file path** to
   `app.py` → **Deploy**.
4. Streamlit Cloud installs everything from `requirements.txt`
   automatically — no extra config needed.

Note: SQLite storage on Streamlit Cloud is **not persistent** across app
restarts/redeploys (the filesystem resets). That's fine for a mini
project/demo. For persistent storage in production you'd swap in a hosted
DB (e.g. Supabase/Postgres) — happy to help wire that up if you need it.
