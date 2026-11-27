"""Demand forecasting model with a time-based train/test split."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# casual / registered are excluded on purpose: they sum to the target (leakage)
FEATURES = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday",
            "weathersit", "temp", "atemp", "hum", "windspeed"]
TARGET = "cnt"
DEFAULT_CUTOFF = "2012-09-01"


@dataclass
class ModelResult:
    test: pd.DataFrame        # test rows with a `predicted` column
    metrics: pd.DataFrame     # benchmark vs model scores
    importance: pd.DataFrame  # permutation importance per feature
    n_train: int
    n_test: int


def _scores(y_true, y_pred) -> dict:
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
            "R²": r2_score(y_true, y_pred)}


def train_and_evaluate(df: pd.DataFrame, cutoff: str = DEFAULT_CUTOFF) -> ModelResult:
    """Train before `cutoff`, evaluate after it, and compare with a simple benchmark."""
    cutoff_ts = pd.Timestamp(cutoff)
    train, test = df[df["dteday"] < cutoff_ts], df[df["dteday"] >= cutoff_ts].copy()
    if train.empty or test.empty:
        raise ValueError("The cutoff date leaves the train or the test set empty.")

    # benchmark: average rentals per (hour, working day) seen in training
    profile = train.groupby(["hr", "workingday"])[TARGET].mean().rename("pred").reset_index()
    benchmark_pred = test[["hr", "workingday"]].merge(profile, on=["hr", "workingday"], how="left")["pred"]
    benchmark_pred = benchmark_pred.fillna(train[TARGET].mean()).to_numpy()

    model = HistGradientBoostingRegressor(loss="poisson", max_iter=400, learning_rate=0.08, random_state=42)
    model.fit(train[FEATURES], train[TARGET])
    test["predicted"] = model.predict(test[FEATURES])

    metrics = pd.DataFrame({
        "Hour x working-day average": _scores(test[TARGET], benchmark_pred),
        "Gradient boosting": _scores(test[TARGET], test["predicted"]),
    }).T

    perm = permutation_importance(model, test[FEATURES], test[TARGET], n_repeats=5, random_state=42,
                                  scoring="neg_mean_absolute_error")
    importance = pd.DataFrame({"feature": FEATURES, "importance": perm.importances_mean})

    return ModelResult(test=test, metrics=metrics, importance=importance,
                       n_train=len(train), n_test=len(test))
