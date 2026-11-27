"""Plain-language conclusions computed from the currently selected data."""
from __future__ import annotations

import pandas as pd

from src.data import DAY_TYPES

MIN_HOURS = 20  # ignore groups too small to say anything about


def _share(delta: float, noun: str) -> str:
    return f"{abs(delta):.0%} {'more' if delta >= 0 else 'fewer'} {noun}"


def build_conclusions(df: pd.DataFrame, anomalies: pd.DataFrame | None = None,
                      threshold: float = 0.5, model=None) -> list[str]:
    """Return conclusions that stay true for whatever filters are applied."""
    out: list[str] = []

    # growth
    totals = df.groupby("year")["cnt"].sum()
    if {2011, 2012} <= set(totals.index) and totals[2011] > 0:
        out.append(f"**Demand is growing.** 2012 had {_share(totals[2012] / totals[2011] - 1, 'rentals')} "
                   "than 2011 in this selection.")

    # daily rhythm
    hourly = df.groupby(["day_type", "hr"])["cnt"].mean()
    types = set(hourly.index.get_level_values(0))
    if DAY_TYPES[0] in types and DAY_TYPES[1] in types:
        rush = sorted(hourly[DAY_TYPES[0]].nlargest(2).index)
        leisure = int(hourly[DAY_TYPES[1]].idxmax())
        out.append(f"**People ride to commute and to relax.** On working days demand peaks around "
                   f"{rush[0]}:00 and {rush[1]}:00 (rush hours); on weekends and holidays it peaks "
                   f"around {leisure}:00 instead.")

    # rider types
    reg_share = df["registered"].sum() / df["cnt"].sum()
    text = f"**Registered members carry the system.** They make up {reg_share:.0%} of all rentals"
    work, free = df[df["workingday"] == 1], df[df["workingday"] == 0]
    if len(work) >= MIN_HOURS and len(free) >= MIN_HOURS:
        text += (f", while casual riders are {work['casual'].sum() / work['cnt'].sum():.0%} of working-day "
                 f"rentals but {free['casual'].sum() / free['cnt'].sum():.0%} on weekends and holidays")
    out.append(text + ".")

    # seasons
    season_avg = df.groupby("season_name", observed=True)["cnt"].mean().dropna()
    if len(season_avg) > 1:
        best, worst = season_avg.idxmax(), season_avg.idxmin()
        out.append(f"**Season matters.** {best} averages {season_avg[best]:.0f} rentals per hour "
                   f"versus {season_avg[worst]:.0f} in {worst}.")

    # weather
    wmeans = df.groupby("weather", observed=True)["cnt"].agg(["mean", "size"])
    if {"Clear", "Light Rain/Snow"} <= set(wmeans.index) and \
            wmeans.loc[["Clear", "Light Rain/Snow"], "size"].min() >= MIN_HOURS:
        clear, rain = wmeans.loc["Clear", "mean"], wmeans.loc["Light Rain/Snow", "mean"]
        out.append(f"**Bad weather keeps people off bikes.** Light rain or snow brings "
                   f"{_share(rain / clear - 1, 'rentals per hour')} than clear weather ({rain:.0f} vs {clear:.0f}).")

    # temperature
    bands = df.groupby("temp_band", observed=True)["cnt"].agg(["mean", "size"])
    bands = bands[bands["size"] >= MIN_HOURS]
    if len(bands) > 1:
        out.append(f"**Temperature matters.** Hours in the {bands.index[-1]} band average "
                   f"{bands['mean'].iloc[-1]:.0f} rentals versus {bands['mean'].iloc[0]:.0f} in the "
                   f"{bands.index[0]} band.")

    # unusual days
    if anomalies is not None and len(anomalies) > 0:
        worst_day = anomalies.sort_values("ratio").iloc[0]
        out.append(f"**Storms show up in the data.** {len(anomalies)} day(s) fell below {threshold:.0%} of normal "
                   f"demand; the lowest was {worst_day['dteday']:%d %b %Y} with only {int(worst_day['cnt'])} "
                   f"rentals ({worst_day['ratio']:.0%} of normal).")

    # forecast
    if model is not None:
        bench = model.metrics.loc["Hour x working-day average", "MAE"]
        mae = model.metrics.loc["Gradient boosting", "MAE"]
        out.append(f"**Demand is predictable.** A gradient-boosting model is off by about {mae:.0f} rentals per hour "
                   f"on unseen months, {1 - mae / bench:.0%} better than a simple hour-of-day average ({bench:.0f}).")

    return out
