# 🚲 Capital Bikeshare Dashboard

An interactive Streamlit dashboard that explores two years (2011-2012) of hourly bike rentals from the
UCI [Bike Sharing dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset).

- **Code:** https://github.com/abdoradi/BikeSharing
- **Live app:** https://bikesharing-abdelrahmn-rady.streamlit.app/

## What the app shows

| Tab | Question it answers |
|---|---|
| Growth | How much do people ride, and is it growing? |
| Daily rhythm | When during the day and week do people ride? |
| Riders | Who rides - commuters (registered) or leisure riders (casual)? |
| Season & weather | How do season, temperature, humidity, wind and rain change demand? |
| Unusual days | Which days broke the pattern (storms, extreme weather)? |
| Forecast | Can a simple model predict hourly demand? |
| Data | Browse and download the filtered data |

- **Filters** (sidebar): year, date range, season, weather, day type, hour of day.
- **KPIs:** total rentals, average per hour, registered share, peak hour, 2012 vs 2011 growth.
- **Conclusions:** plain-language findings at the bottom, recalculated for whatever you filter.

## Run locally (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/download_data.py
streamlit run app.py
```

## Project layout

`app.py` (UI) · `src/data.py` (loading & prep) · `src/charts.py` (Plotly charts) ·
`src/insights.py` (conclusions) · `src/model.py` (forecast) · `data/hour.csv` (dataset)
