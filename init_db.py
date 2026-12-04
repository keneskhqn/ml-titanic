import sqlite3
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "batch.db"
CSV_PATH = BASE_DIR / "data" / "Titanic-Dataset.csv"

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

CREATE_TABLES = """
DROP TABLE IF EXISTS predictions;
DROP TABLE IF EXISTS input_data;

CREATE TABLE input_data (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    Pclass   INTEGER NOT NULL,
    Sex      TEXT    NOT NULL,
    Age      REAL,
    SibSp    INTEGER NOT NULL,
    Parch    INTEGER NOT NULL,
    Fare     REAL    NOT NULL,
    Embarked TEXT
);

CREATE TABLE predictions (
    id                   INTEGER PRIMARY KEY REFERENCES input_data(id),
    prediction           INTEGER NOT NULL,
    probability          REAL    NOT NULL,
    prediction_timestamp TEXT    NOT NULL
);
"""


def init_db():
    passengers = pd.read_csv(CSV_PATH)[FEATURES]

    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript(CREATE_TABLES)
        passengers.to_sql("input_data", conn, if_exists="append", index=False)
        conn.commit()
    finally:
        conn.close()

    print(f"Created {DB_PATH.name}: tables input_data and predictions")
    print(f"Inserted {len(passengers)} passengers into input_data")


if __name__ == "__main__":
    init_db()
