import sqlite3
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "batch.db"
MODEL_PATH = BASE_DIR / "model.joblib"

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

NEW_ROWS_QUERY = """
SELECT input_data.*
FROM input_data
LEFT JOIN predictions ON predictions.id = input_data.id
WHERE predictions.id IS NULL
"""


def run_batch():
    conn = sqlite3.connect(DB_PATH)
    try:
        new_rows = pd.read_sql(NEW_ROWS_QUERY, conn)
        if new_rows.empty:
            print("No new rows to predict")
            return 0

        model = joblib.load(MODEL_PATH)

        X = new_rows[FEATURES].replace({None: np.nan})
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)[:, 1]

        results = pd.DataFrame({
            "id": new_rows["id"],
            "prediction": predictions,
            "probability": probabilities.round(3),
            "prediction_timestamp": datetime.now().isoformat(sep=" ", timespec="seconds"),
        })
        results.to_sql("predictions", conn, if_exists="append", index=False)
        conn.commit()
    finally:
        conn.close()

    survived = int(predictions.sum())
    print(f"Predicted {len(results)} new rows: {survived} survived, {len(results) - survived} died")
    return len(results)


if __name__ == "__main__":
    run_batch()
