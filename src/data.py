"""Loading, cleaning and aggregating the UCI Bike Sharing hourly dataset."""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "hour.csv"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"

SEASON_ORDER = ["Winter", "Spring", "Summer", "Fall"]
WEATHER_ORDER = ["Clear", "Mist/Cloudy", "Light Rain/Snow", "Heavy Rain/Snow"]
WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAY_TYPES = ["Working day", "Weekend / holiday"]

REQUIRED_COLUMNS = {
    "dteday", "season", "yr", "mnth", "hr", "holiday", "weekday", "workingday",
    "weathersit", "temp", "atemp", "hum", "windspeed", "casual", "registered", "cnt",
}


def fetch_hour_csv(dest: Path = DATA_PATH) -> Path:
    """Download the UCI zip and save hour.csv to `dest`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(UCI_ZIP_URL, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    dest.write_bytes(archive.read("hour.csv"))
    return dest


def load_hourly(source) -> pd.DataFrame:
    """Read hour.csv from a path or file-like object and validate its columns."""
    raw = pd.read_csv(source)
    missing = REQUIRED_COLUMNS - set(raw.columns)
    if missing:
        raise ValueError(f"The file is not the hourly dataset - missing columns: {sorted(missing)}")
    return raw


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Add readable labels and convert normalised weather values to real units."""
    df = raw.copy()
    df["dteday"] = pd.to_datetime(df["dteday"])
    df["datetime"] = df["dteday"] + pd.to_timedelta(df["hr"], unit="h")

    df["year"] = df["yr"].map({0: 2011, 1: 2012})
    df["month"] = df["dteday"].dt.month
    df["month_name"] = pd.Categorical(df["dteday"].dt.strftime("%b"), MONTH_ORDER, ordered=True)
    df["weekday_name"] = pd.Categorical(df["dteday"].dt.day_name(), WEEKDAY_ORDER, ordered=True)
    df["season_name"] = pd.Categorical(
        df["season"].map({1: "Winter", 2: "Spring", 3: "Summer", 4: "Fall"}), SEASON_ORDER, ordered=True)
    df["weather"] = pd.Categorical(
        df["weathersit"].map({1: "Clear", 2: "Mist/Cloudy", 3: "Light Rain/Snow", 4: "Heavy Rain/Snow"}),
        WEATHER_ORDER, ordered=True)
    df["day_type"] = np.where(df["workingday"] == 1, DAY_TYPES[0], DAY_TYPES[1])

    df["temp_c"] = df["temp"] * (39 - (-8)) + (-8)
    df["feels_like_c"] = df["atemp"] * (50 - (-16)) + (-16)
    df["humidity"] = df["hum"] * 100
    df["wind"] = df["windspeed"] * 67
    df["temp_band"] = pd.cut(df["temp_c"], [-10, 5, 15, 25, 45], labels=["< 5°C", "5-15°C", "15-25°C", "> 25°C"])
    return df


def build_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hourly rows into one row per day."""
    daily = df.groupby("dteday").agg(
        cnt=("cnt", "sum"), casual=("casual", "sum"), registered=("registered", "sum"),
        temp_c=("temp_c", "mean"), humidity=("humidity", "mean"), wind=("wind", "mean"),
        worst_weather=("weathersit", "max"), workingday=("workingday", "first"),
        holiday=("holiday", "first"), year=("year", "first"),
    ).reset_index()
    daily["rolling_7d"] = daily["cnt"].rolling(7, center=True).mean()
    daily["day_type"] = np.select(
        [daily["holiday"] == 1, daily["workingday"] == 1], ["Holiday", "Working day"], default="Weekend")
    return daily


def add_anomaly_baseline(daily: pd.DataFrame) -> pd.DataFrame:
    """Compare each day with the centred 15-day median (absorbs trend and season)."""
    out = daily.copy()
    out["baseline"] = out["cnt"].rolling(15, center=True, min_periods=8).median()
    out["ratio"] = out["cnt"] / out["baseline"]
    return out


def compute_kpis(df: pd.DataFrame) -> dict:
    """Headline numbers for the selected slice of data."""
    totals = df.groupby("year")["cnt"].sum()
    growth = None
    if 2011 in totals.index and 2012 in totals.index and totals[2011] > 0:
        growth = totals[2012] / totals[2011] - 1
    return {
        "total": int(df["cnt"].sum()),
        "avg_per_hour": float(df["cnt"].mean()),
        "registered_share": float(df["registered"].sum() / df["cnt"].sum()),
        "peak_hour": int(df.groupby("hr")["cnt"].mean().idxmax()),
        "growth": growth,
    }
