import sqlite3
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).parent / "batch.db"

LATEST_QUERY = """
SELECT input_data.*, predictions.prediction, predictions.probability, predictions.prediction_timestamp
FROM predictions
JOIN input_data ON input_data.id = predictions.id
ORDER BY predictions.id DESC
LIMIT 10
"""

conn = sqlite3.connect(DB_PATH)
try:
    total_inputs = conn.execute("SELECT COUNT(*) FROM input_data").fetchone()[0]
    total_predictions = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    runs = pd.read_sql(
        "SELECT prediction_timestamp, COUNT(*) AS rows FROM predictions "
        "GROUP BY prediction_timestamp ORDER BY prediction_timestamp",
        conn,
    )
    latest = pd.read_sql(LATEST_QUERY, conn)
finally:
    conn.close()

print(f"input_data: {total_inputs} rows | predictions: {total_predictions} rows "
      f"| waiting: {total_inputs - total_predictions}")
print("\nBatch runs:")
print(runs.to_string(index=False))
print("\nLatest 10 predictions:")
print(latest.to_string(index=False))
