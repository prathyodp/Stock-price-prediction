"""
Step 2 - run the backtest and forecast for every ticker and print a summary table.
The interactive dashboard lives in app.py (streamlit run app.py).

Usage:
  python predict.py                 # all tickers in data/prices.csv
  python predict.py --out results   # also save results/metrics.csv and results/forecasts.csv
"""
import argparse
from pathlib import Path

import pandas as pd

from model import run_backtest

HERE = Path(__file__).parent
DATA_CSV = HERE / "data" / "prices.csv"
SOURCE_TXT = HERE / "data" / "source.txt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="folder to save metrics.csv and forecasts.csv")
    args = ap.parse_args()

    df = pd.read_csv(DATA_CSV, parse_dates=["date"])
    source = SOURCE_TXT.read_text().strip() if SOURCE_TXT.exists() else "unknown"
    print(f"Data source: {source}")
    print(f"Period: {df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}\n")

    rows, fcs = [], []
    for t, g in df.groupby("ticker", sort=True):
        res = run_backtest(t, g)
        m, f = res.metrics, res.forecast
        rows.append({
            "ticker": t,
            "model_MAE": m["mae_model"], "naive_MAE": m["mae_naive"],
            "model_RMSE": m["rmse_model"], "naive_RMSE": m["rmse_naive"],
            "direction_acc_pct": m["dir_acc"],
            "strategy_ret_pct": m["strategy_return"], "buyhold_ret_pct": m["buyhold_return"],
        })
        fcs.append({"ticker": t, "last_date": f["last_date"], "last_close": f["last_close"],
                    "forecast_date": f["date"], "forecast_close": f["price"],
                    "forecast_change_pct": f["change_pct"]})

    metrics = pd.DataFrame(rows).round(2)
    forecasts = pd.DataFrame(fcs)
    forecasts = forecasts.round({"last_close": 2, "forecast_close": 2, "forecast_change_pct": 2})
    print(metrics.to_string(index=False))
    print("\nNext-session forecasts (model refit on all history):")
    print(forecasts.to_string(index=False))
    print("\nReminder: daily prices are close to a random walk. Compare the model with the naive baseline,")
    print("and remember that strategy returns are before transaction costs.")

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(out / "metrics.csv", index=False)
        forecasts.to_csv(out / "forecasts.csv", index=False)
        print(f"\nSaved to {out.resolve()}")


if __name__ == "__main__":
    main()
