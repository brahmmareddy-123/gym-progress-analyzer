"""
db.py — SQLite helper functions for the Gym Workout Progress Analyzer.

Handles creating the database, inserting new workout log entries, and
fetching a user's workout history for progress visualization.
"""

import sqlite3
from datetime import date

DB_PATH = "gym_progress.db"


def init_db(db_path: str = DB_PATH):
    """Create the workouts table if it doesn't already exist."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS workouts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_name TEXT NOT NULL,
            log_date TEXT NOT NULL,
            workout_type TEXT NOT NULL,
            duration_hours REAL NOT NULL,
            avg_bpm INTEGER NOT NULL,
            weight_kg REAL NOT NULL,
            calories_burned REAL NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def add_workout(
    user_name: str,
    workout_type: str,
    duration_hours: float,
    avg_bpm: int,
    weight_kg: float,
    calories_burned: float,
    log_date: str = None,
    db_path: str = DB_PATH,
):
    """Insert a new workout log entry."""
    if log_date is None:
        log_date = date.today().isoformat()

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO workouts
            (user_name, log_date, workout_type, duration_hours, avg_bpm, weight_kg, calories_burned)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (user_name, log_date, workout_type, duration_hours, avg_bpm, weight_kg, calories_burned),
    )
    conn.commit()
    conn.close()


def get_workouts(user_name: str, db_path: str = DB_PATH):
    """Return all workout log entries for a given user, ordered by date."""
    import pandas as pd

    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        "SELECT * FROM workouts WHERE user_name = ? ORDER BY log_date ASC",
        conn,
        params=(user_name,),
    )
    conn.close()
    return df


def get_all_users(db_path: str = DB_PATH):
    """Return a list of distinct users who have logged workouts."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT DISTINCT user_name FROM workouts")
    users = [row[0] for row in cur.fetchall()]
    conn.close()
    return users


def delete_workout(entry_id: int, db_path: str = DB_PATH):
    """Delete a single workout entry by its id."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("DELETE FROM workouts WHERE id = ?", (entry_id,))
    conn.commit()
    conn.close()
