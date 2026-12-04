import time
from datetime import datetime

import schedule

from batch_predict import run_batch

INTERVAL_MINUTES = 5


def job():
    print(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] Running batch prediction...")
    try:
        run_batch()
    except Exception as error:
        print(f"Batch failed: {error}")


if __name__ == "__main__":
    schedule.every(INTERVAL_MINUTES).minutes.do(job)
    print(f"Scheduler started: batch prediction every {INTERVAL_MINUTES} minutes (Ctrl+C to stop)")
    job()
    while True:
        schedule.run_pending()
        time.sleep(1)
