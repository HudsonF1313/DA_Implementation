# Exam 2, implementation component: format check.
# Put this file in the same folder as predict.py, summary.csv, and train.csv, and run: python check_format.py
import time
from pathlib import Path

import numpy as np
import pandas as pd

from predict import predict

folder = Path(__file__).resolve().parent
train = pd.read_csv(folder / "train.csv", parse_dates=["date"])
start = time.time()
errors, abs_error, pct_error = [], [], []


def run(history, dates, label):
    try:
        y_hat = np.asarray(predict(history.copy(), dates), dtype=float)
    except Exception as e:
        errors.append(f"{label}: predict() raised {type(e).__name__}: {e}")
        return None
    if y_hat.shape != (len(dates),):
        errors.append(f"{label}: expected shape ({len(dates)},), got {y_hat.shape}")
    elif not np.isfinite(y_hat).all() or (y_hat <= 0).any():
        errors.append(f"{label}: predictions must be positive numbers")
    else:
        return y_hat
    return None


# As in the test: one year of history, then October 1 to December 31, 2025
test_dates = pd.date_range("2025-10-01", "2025-12-31")
for home, df in list(train.groupby("home_id"))[:36]:
    history = df.reset_index(drop=True)
    history["home_id"] = "T" + home[1:]  # the test homes are not in train.csv
    if run(history, test_dates, f"{home}, test dates") is None:
        break
seconds = time.time() - start

# As in the validation: history through June 30, then July 1 to September 30, 2025
valid_dates = pd.date_range("2025-07-01", "2025-09-30")
if not errors:
    for home, df in list(train.groupby("home_id"))[:36]:
        history = df[df["date"] < valid_dates[0]].reset_index(drop=True)
        y_hat = run(history, valid_dates, f"{home}, July 1 to September 30")
        if y_hat is None:
            break
        y = df[df["date"] >= valid_dates[0]]["staffing"].to_numpy()
        abs_error.append(np.abs(y - y_hat))
        pct_error.append(100 * np.abs((y - y_hat) / y))

# The summary of the models
try:
    summary = pd.read_csv(folder / "summary.csv")
    columns = ["component", "model", "settings", "training_mae", "validation_mae", "final"]
    if list(summary.columns) != columns:
        errors.append(f"summary.csv: the columns must be {columns}")
    else:
        if not {"linear", "tree", "neural"} <= set(summary["component"].astype(str).str.strip()):
            errors.append("summary.csv: one row for each of linear, tree, and neural is required")
        if summary[["model", "settings", "training_mae", "validation_mae", "final"]].isna().any().any():
            errors.append("summary.csv: some values are missing")
        if (summary["final"].astype(str).str.strip().str.lower() == "yes").sum() != 1:
            errors.append("summary.csv: exactly one row must have 'yes' in the column final (the others: 'no')")
except Exception as e:
    errors.append(f"summary.csv: {type(e).__name__}: {e}")

if errors:
    print("FORMAT CHECK FAILED")
    print("\n".join(errors))
else:
    print("FORMAT CHECK PASSED")
    print(f"Time for 36 homes: {seconds:.1f} seconds (limit: 300 seconds)")
    print(f"July 1 to September 30, first 36 homes: MAE = {np.mean(abs_error):.2f}, MAPE = {np.mean(pct_error):.2f}%")
    print("These values are not a validation result if your model was fit using these homes or dates.")
