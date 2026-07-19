"""
train_model.py

Trains a Linear Regression model (scikit-learn) on the Gym Members Exercise
Dataset to predict Calories_Burned from workout/body features. Saves the
trained model + label encoder + feature list to model/ as pickle files.

Run this once (or whenever you change the dataset) before launching the
Streamlit app:

    python train_model.py
"""

import pickle
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score

DATA_PATH = "data/gym_members_exercise_tracking.csv"
MODEL_PATH = "model/calorie_model.pkl"

FEATURES = [
    "Age",
    "Weight (kg)",
    "Height (m)",
    "Avg_BPM",
    "Session_Duration (hours)",
    "Workout_Frequency (days/week)",
    "Experience_Level",
    "Workout_Type_encoded",
]
TARGET = "Calories_Burned"


def main():
    df = pd.read_csv(DATA_PATH)

    # Encode the categorical Workout_Type column so Linear Regression can use it
    encoder = LabelEncoder()
    df["Workout_Type_encoded"] = encoder.fit_transform(df["Workout_Type"])

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print(f"Model trained.")
    print(f"  MAE : {mae:.2f} calories")
    print(f"  R^2 : {r2:.3f}")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(
            {
                "model": model,
                "encoder": encoder,
                "features": FEATURES,
            },
            f,
        )
    print(f"Saved model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
