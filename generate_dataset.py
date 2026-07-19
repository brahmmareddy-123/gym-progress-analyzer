"""
generate_dataset.py

Generates a synthetic version of the "Gym Members Exercise Dataset" with the
same columns/structure as the popular Kaggle dataset, so the project can run
fully offline without needing an internet download.

If you have the real dataset (gym_members_exercise_tracking.csv from Kaggle),
just drop it into the data/ folder with the same name and skip running this
script — app.py will use whichever CSV is present.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 973  # similar size to the real Kaggle dataset

genders = np.random.choice(["Male", "Female"], size=N, p=[0.55, 0.45])
age = np.random.randint(18, 60, size=N)

workout_types = np.random.choice(
    ["Yoga", "HIIT", "Cardio", "Strength"], size=N, p=[0.2, 0.25, 0.3, 0.25]
)

height_m = np.round(np.random.normal(1.70, 0.09, size=N), 2)
height_m = np.clip(height_m, 1.45, 2.05)

weight_kg = np.round(
    np.random.normal(75, 15, size=N) + (age - 35) * 0.15, 1
)
weight_kg = np.clip(weight_kg, 40, 130)

bmi = np.round(weight_kg / (height_m ** 2), 2)

experience_level = np.random.choice([1, 2, 3], size=N, p=[0.5, 0.35, 0.15])
workout_frequency = np.clip(
    np.random.poisson(2 + experience_level * 0.8, size=N), 1, 7
)

session_duration = np.round(
    np.random.normal(1.0 + experience_level * 0.15, 0.3, size=N), 2
)
session_duration = np.clip(session_duration, 0.25, 2.5)

max_bpm = np.random.randint(170, 200, size=N)
resting_bpm = np.random.randint(50, 75, size=N)
avg_bpm = (
    resting_bpm + (max_bpm - resting_bpm) * np.random.uniform(0.4, 0.75, size=N)
).astype(int)

# Calories burned depends on duration, intensity (avg bpm), weight, experience
intensity_factor = {"Yoga": 0.7, "Cardio": 1.15, "HIIT": 1.35, "Strength": 1.0}
intensity = np.array([intensity_factor[w] for w in workout_types])

calories_burned = (
    session_duration * 60 * 6.5 * intensity
    + (avg_bpm - 70) * 2.0
    + weight_kg * 0.4
    + experience_level * 15
    + np.random.normal(0, 40, size=N)
)
calories_burned = np.round(np.clip(calories_burned, 100, 1800), 1)

fat_percentage = np.round(
    np.clip(
        np.random.normal(
            np.where(genders == "Male", 20, 27), 6, size=N
        )
        - experience_level * 1.5,
        8,
        45,
    ),
    1,
)

water_intake = np.round(np.random.normal(2.5, 0.6, size=N), 2)
water_intake = np.clip(water_intake, 1.0, 5.0)

df = pd.DataFrame(
    {
        "Age": age,
        "Gender": genders,
        "Weight (kg)": weight_kg,
        "Height (m)": height_m,
        "Max_BPM": max_bpm,
        "Avg_BPM": avg_bpm,
        "Resting_BPM": resting_bpm,
        "Session_Duration (hours)": session_duration,
        "Calories_Burned": calories_burned,
        "Workout_Type": workout_types,
        "Fat_Percentage": fat_percentage,
        "Water_Intake (liters)": water_intake,
        "Workout_Frequency (days/week)": workout_frequency,
        "Experience_Level": experience_level,
        "BMI": bmi,
    }
)

df.to_csv("data/gym_members_exercise_tracking.csv", index=False)
print(f"Generated dataset with {len(df)} rows -> data/gym_members_exercise_tracking.csv")
print(df.head())
