# Exam 2, implementation component: prediction function.
# Replace the body of predict() with your model. Do not train your model here:
# train it in your notebook, save it, and load the saved file below.
from pathlib import Path

import numpy as np
import pandas as pd

folder = Path(__file__).resolve().parent

# Example: load a model that was saved in the notebook using joblib.dump(model, "model.joblib")
# import joblib
# model = joblib.load(folder / "model.joblib")


# history: the daily data of ONE home, in order of date, with the same columns as train.csv.
#          The home may not be in train.csv.
# dates:   the days to predict (a pandas DatetimeIndex), starting the day after history ends.
# Returns one predicted staffing intensity for each day in dates.
def predict(history, dates):
    # Baseline: the value of the same day of the week in the last seven days of history
    last_week = history.tail(7)
    value = dict(zip(pd.to_datetime(last_week["date"]).dt.dayofweek, last_week["staffing"]))
    return np.array([value[d.dayofweek] for d in dates])
