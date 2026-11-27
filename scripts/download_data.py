"""Download hour.csv from UCI into data/hour.csv (run once)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import DATA_PATH, fetch_hour_csv  # noqa: E402

if __name__ == "__main__":
    try:
        path = fetch_hour_csv()
    except Exception as exc:  # network / zip problems
        sys.exit(f"Download failed: {exc}\nDownload the zip manually and copy hour.csv to {DATA_PATH}")
    print(f"Saved {path}")
