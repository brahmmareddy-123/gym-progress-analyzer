"""
app.py — Gym Workout Progress Analyzer

A Streamlit app that:
  1. Explores the Gym Members Exercise Dataset
  2. Predicts calories burned for a workout using a trained Linear Regression model
  3. Lets a user log their own workouts into a local SQLite database
  4. Visualizes that user's progress over time (weight trend, calories trend,
     workout frequency) with a linear trend line

Tech stack: Streamlit + Python + Scikit-learn (Linear Regression) + SQLite +
Pandas/NumPy + Matplotlib
"""

import os
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from db import init_db, add_workout, get_workouts, get_all_users

DATA_PATH = "data/gym_members_exercise_tracking.csv"
MODEL_PATH = "model/calorie_model.pkl"

st.set_page_config(
    page_title="Gym Workout Progress Analyzer",
    page_icon="🏋️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Setup: init DB, load dataset, load model
# ---------------------------------------------------------------------------
init_db()


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


df = load_dataset()
model_bundle = load_model()

# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
st.sidebar.title("🏋️ Gym Progress Analyzer")
page = st.sidebar.radio(
    "Navigate",
    ["Dataset Overview", "Calorie Predictor", "Log a Workout", "My Progress"],
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Tech stack: Streamlit · Python · Scikit-learn (Linear Regression) · "
    "SQLite · Pandas/NumPy · Matplotlib"
)

# ---------------------------------------------------------------------------
# Page 1: Dataset Overview
# ---------------------------------------------------------------------------
if page == "Dataset Overview":
    st.title("Dataset Overview")
    st.write(
        "Exploring the **Gym Members Exercise Dataset** — the base data used "
        "to train the calorie-prediction model."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", len(df))
    col2.metric("Avg Calories Burned", f"{df['Calories_Burned'].mean():.0f}")
    col3.metric("Avg Session (hrs)", f"{df['Session_Duration (hours)'].mean():.2f}")
    col4.metric("Avg BMI", f"{df['BMI'].mean():.1f}")

    st.subheader("Sample Data")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Calories Burned by Workout Type")
    fig, ax = plt.subplots(figsize=(8, 4))
    df.groupby("Workout_Type")["Calories_Burned"].mean().sort_values().plot(
        kind="barh", ax=ax, color="#FF4B4B"
    )
    ax.set_xlabel("Avg Calories Burned")
    ax.set_ylabel("")
    st.pyplot(fig)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Session Duration vs Calories Burned")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.scatter(
            df["Session_Duration (hours)"], df["Calories_Burned"],
            alpha=0.4, color="#4B7BFF", s=15,
        )
        ax2.set_xlabel("Session Duration (hours)")
        ax2.set_ylabel("Calories Burned")
        st.pyplot(fig2)

    with col_b:
        st.subheader("Experience Level Distribution")
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        df["Experience_Level"].value_counts().sort_index().plot(
            kind="bar", ax=ax3, color="#22C55E"
        )
        ax3.set_xlabel("Experience Level (1=Beginner, 3=Advanced)")
        ax3.set_ylabel("Count")
        st.pyplot(fig3)

# ---------------------------------------------------------------------------
# Page 2: Calorie Predictor (Linear Regression)
# ---------------------------------------------------------------------------
elif page == "Calorie Predictor":
    st.title("AI Calorie Predictor")
    st.write(
        "Enter your workout details below. A **Linear Regression** model "
        "trained on the gym dataset predicts calories burned."
    )

    if model_bundle is None:
        st.error(
            "No trained model found. Run `python train_model.py` first to "
            "generate `model/calorie_model.pkl`."
        )
    else:
        model = model_bundle["model"]
        encoder = model_bundle["encoder"]
        features = model_bundle["features"]

        col1, col2 = st.columns(2)
        with col1:
            age = st.slider("Age", 16, 70, 28)
            weight = st.number_input("Weight (kg)", 35.0, 160.0, 70.0)
            height = st.number_input("Height (m)", 1.40, 2.10, 1.72)
            avg_bpm = st.slider("Average Heart Rate (BPM)", 80, 190, 130)
        with col2:
            duration = st.slider("Session Duration (hours)", 0.25, 3.0, 1.0, 0.05)
            frequency = st.slider("Workout Frequency (days/week)", 1, 7, 3)
            experience = st.selectbox(
                "Experience Level", [1, 2, 3],
                format_func=lambda x: {1: "Beginner", 2: "Intermediate", 3: "Advanced"}[x],
            )
            workout_type = st.selectbox("Workout Type", list(encoder.classes_))

        if st.button("Predict Calories Burned", type="primary"):
            wtype_encoded = encoder.transform([workout_type])[0]
            input_row = pd.DataFrame(
                [[age, weight, height, avg_bpm, duration, frequency, experience, wtype_encoded]],
                columns=features,
            )
            prediction = model.predict(input_row)[0]
            st.success(f"Predicted calories burned: **{prediction:.0f} kcal**")

            st.caption(
                f"Model trained via Linear Regression on {len(df)} historical "
                "sessions from the gym dataset."
            )

# ---------------------------------------------------------------------------
# Page 3: Log a Workout
# ---------------------------------------------------------------------------
elif page == "Log a Workout":
    st.title("Log a Workout")
    st.write("Save today's workout to your personal progress database (SQLite).")

    existing_users = get_all_users()
    name_choice = st.selectbox(
        "Who are you?",
        ["-- New user --"] + existing_users,
    )
    if name_choice == "-- New user --":
        user_name = st.text_input("Enter your name")
    else:
        user_name = name_choice

    col1, col2 = st.columns(2)
    with col1:
        log_date = st.date_input("Date")
        workout_type = st.selectbox(
            "Workout Type", ["Cardio", "Strength", "HIIT", "Yoga"]
        )
        duration = st.number_input("Duration (hours)", 0.1, 5.0, 1.0, 0.1)
    with col2:
        avg_bpm = st.number_input("Average BPM", 60, 210, 130)
        weight = st.number_input("Current Weight (kg)", 35.0, 160.0, 70.0)
        calories = st.number_input(
            "Calories Burned (optional — leave 0 to auto-estimate)", 0.0, 2000.0, 0.0
        )

    if st.button("Save Workout", type="primary"):
        if not user_name:
            st.warning("Please enter your name first.")
        else:
            if calories == 0.0 and model_bundle is not None:
                model = model_bundle["model"]
                encoder = model_bundle["encoder"]
                features = model_bundle["features"]
                wtype_encoded = encoder.transform([workout_type])[0]
                input_row = pd.DataFrame(
                    [[30, weight, 1.72, avg_bpm, duration, 3, 2, wtype_encoded]],
                    columns=features,
                )
                calories = float(model.predict(input_row)[0])

            add_workout(
                user_name=user_name,
                workout_type=workout_type,
                duration_hours=duration,
                avg_bpm=avg_bpm,
                weight_kg=weight,
                calories_burned=calories,
                log_date=str(log_date),
            )
            st.success(f"Workout saved for {user_name} on {log_date}!")

# ---------------------------------------------------------------------------
# Page 4: My Progress
# ---------------------------------------------------------------------------
elif page == "My Progress":
    st.title("My Progress")

    existing_users = get_all_users()
    if not existing_users:
        st.info("No workouts logged yet. Go to **Log a Workout** to add your first entry.")
    else:
        user_name = st.selectbox("Select user", existing_users)
        history = get_workouts(user_name)

        if history.empty:
            st.info("No entries for this user yet.")
        else:
            history["log_date"] = pd.to_datetime(history["log_date"])
            history = history.sort_values("log_date")

            col1, col2, col3 = st.columns(3)
            col1.metric("Total Workouts", len(history))
            col2.metric("Total Calories Burned", f"{history['calories_burned'].sum():.0f}")
            col3.metric(
                "Weight Change (kg)",
                f"{history['weight_kg'].iloc[-1] - history['weight_kg'].iloc[0]:+.1f}",
            )

            st.subheader("Weight Over Time (with trend line)")
            fig, ax = plt.subplots(figsize=(9, 4))
            x = np.arange(len(history))
            y = history["weight_kg"].values
            ax.plot(history["log_date"], y, "o-", color="#4B7BFF", label="Weight")
            if len(history) >= 2:
                coeffs = np.polyfit(x, y, 1)
                trend = np.poly1d(coeffs)
                ax.plot(
                    history["log_date"], trend(x), "--", color="#FF4B4B",
                    label=f"Trend ({coeffs[0]:+.2f} kg/session)",
                )
            ax.set_ylabel("Weight (kg)")
            ax.legend()
            fig.autofmt_xdate()
            st.pyplot(fig)

            st.subheader("Calories Burned per Session")
            fig2, ax2 = plt.subplots(figsize=(9, 4))
            ax2.bar(history["log_date"].dt.strftime("%b %d"), history["calories_burned"], color="#22C55E")
            ax2.set_ylabel("Calories Burned")
            plt.xticks(rotation=45, ha="right")
            st.pyplot(fig2)

            st.subheader("Full Log")
            st.dataframe(
                history[["log_date", "workout_type", "duration_hours", "avg_bpm", "weight_kg", "calories_burned"]],
                use_container_width=True,
            )
