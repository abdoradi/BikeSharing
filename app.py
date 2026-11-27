from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from src import charts
from src.data import (DATA_PATH, DAY_TYPES, SEASON_ORDER, WEATHER_ORDER, add_anomaly_baseline,
                      build_daily, compute_kpis, load_hourly, prepare)
from src.insights import build_conclusions
from src.model import train_and_evaluate

st.set_page_config(page_title="Capital Bikeshare Dashboard", page_icon="🚲", layout="wide")


def show(fig) -> None:
    st.plotly_chart(fig, width="stretch")


# ---------- data ----------
@st.cache_data(show_spinner="Loading data...")
def load_prepared(file_bytes: bytes | None = None) -> pd.DataFrame:
    source = io.BytesIO(file_bytes) if file_bytes else DATA_PATH
    return prepare(load_hourly(source))


def get_dataframe() -> pd.DataFrame:
    if DATA_PATH.exists():
        return load_prepared()
    st.warning("`data/hour.csv` was not found. Upload it below "
               "(or run `python scripts/download_data.py` and refresh).")
    uploaded = st.file_uploader("Upload hour.csv from the UCI Bike Sharing dataset", type="csv")
    if uploaded is None:
        st.stop()
    return load_prepared(uploaded.getvalue())


@st.cache_data(show_spinner="Training model...")
def run_model(_df: pd.DataFrame, data_key: int):
    return train_and_evaluate(_df)


# ---------- sidebar filters ----------
def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filters")
    years = st.sidebar.multiselect("Year", [2011, 2012], default=[2011, 2012])
    min_date, max_date = df["dteday"].min().date(), df["dteday"].max().date()
    date_range = st.sidebar.date_input("Date range", value=(min_date, max_date),
                                       min_value=min_date, max_value=max_date)
    seasons = st.sidebar.multiselect("Season", SEASON_ORDER, default=SEASON_ORDER)
    weathers = st.sidebar.multiselect("Weather", WEATHER_ORDER, default=WEATHER_ORDER)
    day_types = st.sidebar.multiselect("Day type", DAY_TYPES, default=DAY_TYPES)
    hours = st.sidebar.slider("Hour of day", 0, 23, (0, 23))

    if len(date_range) != 2:
        st.info("Pick an end date to apply the date filter.")
        st.stop()
    start, end = date_range

    mask = (
        df["year"].isin(years)
        & df["dteday"].between(pd.Timestamp(start), pd.Timestamp(end))
        & df["season_name"].isin(seasons)
        & df["weather"].isin(weathers)
        & df["day_type"].isin(day_types)
        & df["hr"].between(*hours)
    )
    return df[mask]


# ---------- header, filters, KPIs ----------
st.title("🚲 Capital Bikeshare - Demand Dashboard")
st.caption("Hourly rentals 2011-2012 (UCI Bike Sharing dataset). Use the sidebar filters - "
           "every chart, number and conclusion updates.")

full_df = get_dataframe()
view = apply_filters(full_df)
if view.empty:
    st.warning("No data matches the current filters.")
    st.stop()

kpi = compute_kpis(view)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total rentals", f"{kpi['total']:,}")
c2.metric("Avg rentals / hour", f"{kpi['avg_per_hour']:.0f}")
c3.metric("Registered share", f"{kpi['registered_share']:.0%}")
c4.metric("Peak hour", f"{kpi['peak_hour']}:00")
c5.metric("2012 vs 2011", f"{kpi['growth']:+.0%}" if kpi["growth"] is not None else "n/a",
          help="Needs both years in the selection; use the same months in both years for a fair figure.")

daily = build_daily(view)

# ---------- one tab per question ----------
tab_overview, tab_patterns, tab_riders, tab_weather, tab_anomaly, tab_model, tab_data = st.tabs(
    ["Growth", "Daily rhythm", "Riders", "Season & weather", "Unusual days", "Forecast", "Data"])

with tab_overview:
    st.subheader("How much do people ride, and is it growing?")
    show(charts.daily_trend(daily))
    left, right = st.columns(2)
    with left:
        show(charts.monthly_trend(view))
    with right:
        show(charts.demand_distribution(view))

with tab_patterns:
    st.subheader("When during the day and week do people ride?")
    show(charts.hourly_profile(view))
    left, right = st.columns(2)
    with left:
        show(charts.weekday_hour_heatmap(view))
    with right:
        show(charts.day_type_box(daily))

with tab_riders:
    st.subheader("Who rides - commuters or leisure riders?")
    show(charts.rider_hourly(view))
    show(charts.casual_share_by_weekday(view))

with tab_weather:
    st.subheader("How do season and weather change demand?")
    left, right = st.columns(2)
    with left:
        show(charts.season_bars(view))
    with right:
        show(charts.weather_bar(view))
    st.caption("Heavy rain/snow has only 3 hours in the whole dataset - treat it as anecdotal.")
    show(charts.month_box(view))
    show(charts.weather_curves(view))
    left, right = st.columns(2)
    with left:
        show(charts.temperature_scatter(view))
    with right:
        show(charts.temp_hour_heatmap(view))
    show(charts.correlation_heatmap(view))

with tab_anomaly:
    st.subheader("Which days broke the pattern?")
    threshold = st.slider("Flag days below this share of the 15-day median", 0.1, 0.9, 0.5, 0.05)
    # baseline needs consecutive days, so compute on the full data, then cut to the selected range
    full_daily = add_anomaly_baseline(build_daily(full_df))
    in_range = full_daily[full_daily["dteday"].between(daily["dteday"].min(), daily["dteday"].max())]
    anomalies = in_range[in_range["ratio"] < threshold]
    show(charts.anomaly_chart(in_range, anomalies, threshold))
    table = anomalies.sort_values("ratio")[
        ["dteday", "cnt", "baseline", "ratio", "worst_weather", "temp_c", "wind", "humidity"]].round(
        {"baseline": 0, "ratio": 2, "temp_c": 1, "wind": 1, "humidity": 1})
    st.dataframe(table, width="stretch", hide_index=True)

with tab_model:
    st.subheader("Can we predict demand?")
    st.write("Gradient boosting trained on data before **2012-09-01**, tested on Sep-Dec 2012. "
             "It always uses the full dataset - sidebar filters do not apply here.")
    result = run_model(full_df, len(full_df))
    st.caption(f"Train: {result.n_train:,} rows | Test: {result.n_test:,} rows")
    st.dataframe(result.metrics.round(2), width="stretch")
    window = result.test["dteday"] < result.test["dteday"].min() + pd.Timedelta(days=14)
    show(charts.forecast_chart(result.test[window]))
    show(charts.importance_chart(result.importance))

with tab_data:
    st.write(f"{len(view):,} hourly rows in the current selection")
    st.dataframe(view.drop(columns=["temp_band"]).head(500), width="stretch", hide_index=True)
    st.download_button("Download filtered data (CSV)", view.to_csv(index=False).encode("utf-8"),
                       file_name="bike_sharing_filtered.csv", mime="text/csv")

# ---------- conclusions ----------
st.divider()
st.header("Conclusions")
st.caption("Written from the data currently selected in the sidebar.")
for sentence in build_conclusions(view, anomalies, threshold, result):
    st.markdown(f"- {sentence}")
