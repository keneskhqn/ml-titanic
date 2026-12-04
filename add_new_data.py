import sqlite3
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "batch.db"
CSV_PATH = BASE_DIR / "data" / "Titanic-Dataset.csv"

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]


def add_new_data(count):
    new_passengers = pd.read_csv(CSV_PATH)[FEATURES].sample(count)

    conn = sqlite3.connect(DB_PATH)
    try:
        new_passengers.to_sql("input_data", conn, if_exists="append", index=False)
        conn.commit()
        total = conn.execute("SELECT COUNT(*) FROM input_data").fetchone()[0]
    finally:
        conn.close()

    print(f"Added {count} new passengers to input_data (total rows: {total})")


if __name__ == "__main__":
    add_new_data(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
