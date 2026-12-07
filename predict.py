
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


folder = Path(__file__).resolve().parent
bundle = joblib.load(folder / "model.joblib")


def clean_history(history):
    history = history.copy()

    history["date"] = pd.to_datetime(
        history["date"],
        errors="coerce"
    )

    if history["date"].isna().any():
        raise ValueError("History contains an invalid date.")

    if history["home_id"].nunique() != 1:
        raise ValueError("History must contain exactly one home.")

    history = history.sort_values("date")

    if history["date"].duplicated().any():
        raise ValueError("History contains duplicate dates.")

    numeric_columns = [
        "census", "hrs_rn", "hrs_lpn",
        "hrs_cna", "hrs_contract", "staffing"
    ]

    for column in numeric_columns:
        history[column] = pd.to_numeric(
            history[column],
            errors="coerce"
        )

        history[column] = history[column].replace(
            [np.inf, -np.inf],
            np.nan
        )

    history.loc[history["census"] <= 0, "census"] = np.nan
    history.loc[history["staffing"] <= 0, "staffing"] = np.nan

    hour_columns = [
        "hrs_rn", "hrs_lpn", "hrs_cna", "hrs_contract"
    ]

    for column in hour_columns:
        history.loc[history[column] < 0, column] = np.nan

    # Try reconstructing unusable staffing values from valid components.
    nursing_hours = history[
        ["hrs_rn", "hrs_lpn", "hrs_cna"]
    ].sum(axis=1, min_count=3)

    reconstructed = 60 * nursing_hours / history["census"]
    reconstructed = reconstructed.where(reconstructed > 0)

    history["staffing"] = history["staffing"].fillna(reconstructed)

    # Add any missing dates within the supplied history.
    complete_dates = pd.date_range(
        history["date"].min(),
        history["date"].max()
    )

    history = history.set_index("date").reindex(complete_dates)
    history.index.name = "date"
    history = history.reset_index()

    # These fields describe the home.
    for column in ["home_id", "state", "size"]:
        history[column] = history[column].ffill().bfill()

    if history[["state", "size"]].isna().any().any():
        raise ValueError("Home state or size is missing.")

    # Only the supplied historical period is used for these fallbacks.
    weekday = history["date"].dt.dayofweek
    weekday_median = history["staffing"].groupby(weekday).transform("median")

    history["staffing"] = history["staffing"].fillna(weekday_median)
    history["staffing"] = history["staffing"].fillna(
        history["staffing"].median()
    )

    history["census"] = history["census"].ffill().bfill()

    if history[["staffing", "census"]].isna().any().any():
        raise ValueError("Insufficient valid staffing or census history.")

    if len(history) < 84:
        raise ValueError("At least 84 days of history are required.")

    return history

def make_features(history, dates):
    history = history.copy()
    history["date"] = pd.to_datetime(history["date"])
    history = history.sort_values("date")
    history["weekday"] = history["date"].dt.dayofweek

    dates = pd.DatetimeIndex(dates)
    cutoff = history["date"].max()

    # Check that the requested dates really are in the future.
    if (dates <= cutoff).any():
        raise ValueError("Forecast dates must be after the history cutoff.")

    recent_4 = history[
        history["date"] > cutoff - pd.Timedelta(days=28)
    ]

    recent_8 = history[
        history["date"] > cutoff - pd.Timedelta(days=56)
    ]

    recent_12 = history[
        history["date"] > cutoff - pd.Timedelta(days=84)
    ]

    previous_4 = history[
        (history["date"] > cutoff - pd.Timedelta(days=56))
        & (history["date"] <= cutoff - pd.Timedelta(days=28))
    ]

    # Typical staffing for each weekday over different windows.
    weekday_4 = recent_4.groupby("weekday")["staffing"].mean()
    weekday_8 = recent_8.groupby("weekday")["staffing"].mean()
    weekday_12 = recent_12.groupby("weekday")["staffing"].mean()

    recent_average = recent_4["staffing"].mean()
    previous_average = previous_4["staffing"].mean()

    features = pd.DataFrame(index=range(len(dates)))

    features["days_ahead"] = (dates - cutoff).days

    forecast_weekdays = pd.Series(dates.dayofweek)

    features["weekday_mean_4w"] = forecast_weekdays.map(weekday_4)
    features["weekday_mean_8w"] = forecast_weekdays.map(weekday_8)
    features["weekday_mean_12w"] = forecast_weekdays.map(weekday_12)

    features["staffing_mean_4w"] = recent_average
    features["staffing_mean_12w"] = recent_12["staffing"].mean()

    features["staffing_change_4w"] = recent_average - previous_average
    features["staffing_std_4w"] = recent_4["staffing"].std()
    features["census_mean_4w"] = recent_4["census"].mean()

    # Represent weekdays as separate yes/no inputs.
    # Monday is the reference category, so it does not need a column.
    for weekday in range(1, 7):
        features[f"weekday_{weekday}"] = (
            forecast_weekdays == weekday
        ).astype(int)

    # State and size are categories, not numerical rankings.
    # FL and small are the reference categories.
    state = history["state"].iloc[-1]
    size = history["size"].iloc[-1]

    features["state_IL"] = int(state == "IL")
    features["state_IN"] = int(state == "IN")

    features["size_medium"] = int(size == "medium")
    features["size_large"] = int(size == "large")

    return features


def predict(history, dates):
    dates = pd.DatetimeIndex(dates)

    if len(dates) == 0:
        return np.array([], dtype=float)

    history = clean_history(history)
    features = make_features(history, dates)

    model_inputs = features[bundle["feature_columns"]]

    if not np.isfinite(model_inputs.to_numpy()).all():
        raise ValueError("Forecast features contain invalid values.")

    ridge_predictions = bundle["ridge_model"].predict(model_inputs)

    minimum = bundle["minimum_prediction"]
    ridge_predictions = np.maximum(ridge_predictions, minimum)

    weekday_weight = bundle["weekday_weight_within_average"]

    historical_average = (
        weekday_weight * features["weekday_mean_4w"].to_numpy()
        + (1 - weekday_weight) * features["staffing_mean_4w"].to_numpy()
    )

    ridge_weight = bundle["ridge_weight"]

    predictions = (
        ridge_weight * ridge_predictions
        + (1 - ridge_weight) * historical_average
    )

    return np.maximum(predictions, minimum)
