"""Plotly figure builders. Each function takes a DataFrame and returns a Figure."""
from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import pandas as pd

from src.data import MONTH_ORDER, SEASON_ORDER, WEATHER_ORDER, WEEKDAY_ORDER

TEMPLATE = "plotly_white"
HEIGHT = 430


def _style(fig: go.Figure, height: int = HEIGHT) -> go.Figure:
    fig.update_layout(template=TEMPLATE, height=height, margin=dict(l=10, r=10, t=60, b=10))
    return fig


def _binned_mean(frame: pd.DataFrame, col: str, width: float, min_n: int = 30) -> pd.DataFrame:
    centers = (frame[col] // width) * width + width / 2
    out = frame.groupby(centers)["cnt"].agg(["mean", "size"]).reset_index()
    out.columns = ["x", "avg", "n"]
    return out[out["n"] >= min_n]


# ---------- overview ----------
def monthly_trend(df: pd.DataFrame) -> go.Figure:
    monthly = df.groupby(["year", "month"], as_index=False)["cnt"].sum()
    monthly["month_name"] = monthly["month"].map(lambda m: MONTH_ORDER[m - 1])
    fig = px.line(monthly, x="month_name", y="cnt", color=monthly["year"].astype(str), markers=True,
                  category_orders={"month_name": MONTH_ORDER}, title="Total monthly rentals by year",
                  labels={"cnt": "Total rentals", "month_name": "Month", "color": "Year"})
    return _style(fig)


def daily_trend(daily: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily["dteday"], y=daily["cnt"], mode="lines", name="Daily rentals",
                             line=dict(width=1), opacity=0.45))
    fig.add_trace(go.Scatter(x=daily["dteday"], y=daily["rolling_7d"], mode="lines", name="7-day average",
                             line=dict(width=3)))
    fig.update_layout(title="Daily rentals with 7-day moving average", yaxis_title="Rentals per day",
                      hovermode="x unified")
    return _style(fig)


def demand_distribution(df: pd.DataFrame) -> go.Figure:
    fig = px.histogram(df, x="cnt", nbins=60, marginal="box", title="Distribution of rentals per hour",
                       labels={"cnt": "Rentals in the hour"})
    fig.update_layout(bargap=0.05)
    return _style(fig)


# ---------- daily patterns ----------
def hourly_profile(df: pd.DataFrame) -> go.Figure:
    hourly = df.groupby(["day_type", "hr"], as_index=False)["cnt"].mean()
    fig = px.line(hourly, x="hr", y="cnt", color="day_type", markers=True,
                  title="Average rentals by hour of day",
                  labels={"hr": "Hour of day", "cnt": "Average rentals per hour", "day_type": ""})
    fig.update_xaxes(dtick=1)
    return _style(fig)


def weekday_hour_heatmap(df: pd.DataFrame) -> go.Figure:
    heat = (df.pivot_table(index="weekday_name", columns="hr", values="cnt", aggfunc="mean", observed=True)
              .reindex(WEEKDAY_ORDER))
    fig = px.imshow(heat, aspect="auto", color_continuous_scale="YlOrRd",
                    labels=dict(x="Hour of day", y="", color="Avg rentals"),
                    title="Average rentals - weekday x hour")
    fig.update_xaxes(dtick=1)
    return _style(fig, 400)


def day_type_box(daily: pd.DataFrame) -> go.Figure:
    fig = px.box(daily, x="day_type", y="cnt", color=daily["year"].astype(str), points="outliers",
                 title="Daily rentals by day type",
                 labels={"cnt": "Rentals per day", "day_type": "", "color": "Year"})
    return _style(fig)


# ---------- riders ----------
def rider_hourly(df: pd.DataFrame) -> go.Figure:
    users = (df.melt(id_vars=["day_type", "hr"], value_vars=["casual", "registered"],
                     var_name="user_type", value_name="rentals")
               .groupby(["day_type", "hr", "user_type"], as_index=False)["rentals"].mean())
    fig = px.line(users, x="hr", y="rentals", color="user_type", facet_col="day_type", markers=True,
                  title="Casual vs registered riders by hour",
                  labels={"hr": "Hour of day", "rentals": "Average rentals per hour", "user_type": ""})
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    return _style(fig)


def casual_share_by_weekday(df: pd.DataFrame) -> go.Figure:
    share = df.groupby("weekday_name", observed=True)[["casual", "registered"]].sum().reindex(WEEKDAY_ORDER)
    share["casual_share"] = share["casual"] / (share["casual"] + share["registered"])
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=share.index, y=share["registered"], name="Registered")
    fig.add_bar(x=share.index, y=share["casual"], name="Casual")
    fig.add_scatter(x=share.index, y=share["casual_share"], name="Casual share", mode="lines+markers",
                    secondary_y=True)
    fig.update_layout(barmode="stack", title="Total rentals by weekday and casual share")
    fig.update_yaxes(title_text="Total rentals", secondary_y=False)
    fig.update_yaxes(title_text="Casual share", tickformat=".0%", secondary_y=True)
    return _style(fig)


# ---------- seasonality & weather ----------
def season_bars(df: pd.DataFrame) -> go.Figure:
    data = df.groupby(["season_name", "year"], observed=True)["cnt"].mean().reset_index()
    fig = px.bar(data, x="season_name", y="cnt", color=data["year"].astype(str), barmode="group",
                 category_orders={"season_name": SEASON_ORDER}, title="Average hourly rentals by season",
                 labels={"season_name": "Season", "cnt": "Average rentals per hour", "color": "Year"})
    return _style(fig)


def month_box(df: pd.DataFrame) -> go.Figure:
    fig = px.box(df, x="month_name", y="cnt", color="month_name", category_orders={"month_name": MONTH_ORDER},
                 title="Hourly rentals by month", labels={"month_name": "Month", "cnt": "Rentals per hour"})
    fig.update_layout(showlegend=False)
    return _style(fig)


def weather_bar(df: pd.DataFrame) -> go.Figure:
    table = (df.groupby("weather", observed=True)
               .agg(hours=("cnt", "size"), avg_rentals=("cnt", "mean"))
               .reindex(WEATHER_ORDER).dropna().reset_index())
    fig = px.bar(table, x="weather", y="avg_rentals", text="hours",
                 title="Average rentals per hour by weather (labels = hours observed)",
                 labels={"weather": "Weather", "avg_rentals": "Average rentals per hour"})
    fig.update_traces(texttemplate="n=%{text:,}", textposition="outside")
    return _style(fig)


def weather_curves(df: pd.DataFrame) -> go.Figure:
    panels = [("temp_c", 2, "Temperature (°C)"), ("humidity", 5, "Humidity (%)"), ("wind", 4, "Wind speed (scaled)")]
    fig = make_subplots(rows=1, cols=3, subplot_titles=[p[2] for p in panels], shared_yaxes=True)
    for i, (col, width, _label) in enumerate(panels, start=1):
        binned = _binned_mean(df, col, width)
        fig.add_trace(go.Scatter(x=binned["x"], y=binned["avg"], mode="lines+markers", showlegend=False),
                      row=1, col=i)
    fig.update_yaxes(title_text="Average rentals per hour", row=1, col=1)
    fig.update_layout(title="How weather conditions relate to demand")
    return _style(fig)


def temperature_scatter(df: pd.DataFrame, sample_size: int = 5000) -> go.Figure:
    sample = df.sample(min(sample_size, len(df)), random_state=42)
    fig = px.scatter(sample, x="temp_c", y="cnt", color="weather", opacity=0.5,
                     category_orders={"weather": WEATHER_ORDER},
                     title=f"Temperature vs hourly rentals ({len(sample):,} random hours)",
                     labels={"temp_c": "Temperature (°C)", "cnt": "Rentals per hour", "weather": "Weather"})
    return _style(fig)


def temp_hour_heatmap(df: pd.DataFrame) -> go.Figure:
    heat = df.pivot_table(index="temp_band", columns="hr", values="cnt", aggfunc="mean", observed=True)
    fig = px.imshow(heat, aspect="auto", color_continuous_scale="Viridis",
                    labels=dict(x="Hour of day", y="Temperature band", color="Avg rentals"),
                    title="Average rentals by temperature band and hour")
    fig.update_xaxes(dtick=1)
    return _style(fig, 400)


def correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    cols = ["cnt", "casual", "registered", "temp_c", "feels_like_c", "humidity", "wind",
            "hr", "workingday", "holiday", "weathersit", "season", "yr"]
    fig = px.imshow(df[cols].corr(), text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                    title="Correlation matrix", aspect="auto")
    return _style(fig, 650)


# ---------- anomalies & model ----------
def anomaly_chart(daily: pd.DataFrame, anomalies: pd.DataFrame, threshold: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily["dteday"], y=daily["cnt"], mode="lines", name="Daily rentals", opacity=0.6))
    fig.add_trace(go.Scatter(x=daily["dteday"], y=daily["baseline"], mode="lines", name="15-day median",
                             line=dict(dash="dash")))
    fig.add_trace(go.Scatter(x=anomalies["dteday"], y=anomalies["cnt"], mode="markers",
                             name=f"Anomaly (< {threshold:.0%} of baseline)",
                             marker=dict(size=10, color="red", symbol="x")))
    fig.update_layout(title="Unusually low-demand days", yaxis_title="Rentals per day", hovermode="x unified")
    return _style(fig)


def forecast_chart(view: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=view["datetime"], y=view["cnt"], name="Actual", mode="lines"))
    fig.add_trace(go.Scatter(x=view["datetime"], y=view["predicted"], name="Predicted", mode="lines",
                             line=dict(dash="dot")))
    fig.update_layout(title="Actual vs predicted - first two weeks of the test period",
                      yaxis_title="Rentals per hour", hovermode="x unified")
    return _style(fig)


def importance_chart(importance: pd.DataFrame) -> go.Figure:
    fig = px.bar(importance.sort_values("importance"), x="importance", y="feature", orientation="h",
                 title="Permutation importance (increase in MAE when shuffled)",
                 labels={"importance": "Increase in MAE (rentals/hour)", "feature": ""})
    return _style(fig)
