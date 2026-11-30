# Stock Price Prediction & Dashboard

A research project: download daily prices (2020-01-01 to 2026-11-12), train a model to predict the next trading day's price, back-test it on unseen data, and explore everything in an interactive Streamlit + Plotly dashboard.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python fetch_data.py          # 1. download real prices from Yahoo Finance (run on your own machine)
python predict.py             # 2. (optional) print the backtest table in the terminal
streamlit run app.py          # 3. open the dashboard in your browser
```

## Dashboard tabs

| Tab | What you see |
|---|---|
| 📈 Price & risk | Candlestick chart with 20/50-day moving averages and volume, drawdown from peak, calendar-year returns. Time range: 1Y / 3Y / All. |
| 🔮 Prediction & backtest | Model vs. naive baseline error, direction accuracy, actual vs. predicted next-day close on the test period, cumulative strategy return vs. buy & hold, error distribution, and the next-session forecast. |
| ⚖️ Compare stocks | Growth of 100 for several stocks, correlation of daily returns, and a summary table. |
| 🗂 Data | Filtered price table with CSV download. |

Sidebar: choose the stock, time range, and whether to show moving averages.

## Other data options

- `python fetch_data.py --csv mine.csv` uses your own file with the columns `date,ticker,open,high,low,close,volume`.
- `python fetch_data.py --demo` creates synthetic prices to test the pipeline. The dashboard shows a yellow warning banner while demo data is loaded.
- To change the stocks, edit `TICKERS` in `fetch_data.py`, or run `python fetch_data.py --tickers RELIANCE.NS TCS.NS` for Indian stocks.

## How it works

| Stage | What happens |
|---|---|
| Features | Log returns over 1–10 days, price vs. 5/20/50-day averages, 10/20-day volatility, RSI(14), volume change. Each feature uses only data up to that day's close. |
| Target | The next session's log return. |
| Model | `HistGradientBoostingRegressor` (scikit-learn). |
| Backtest | First 80% of dates for training, last 20% for testing. Rows are never shuffled, because shuffling lets the model see the future. |
| Baseline | "Tomorrow's close = today's close." A model is only useful if its error is lower than this. |
| Strategy | Hold the next day only when the model predicts "up". Returns are **before transaction costs**. |
| Forecast | Model refit on all history, then predicts the next session. |

## Read the results honestly

- Daily stock prices are close to a random walk. Expect the model's error to be only slightly different from the naive baseline, and the direction accuracy to be near 50%. Those are normal results, not failures.
- A good-looking strategy curve on one stock over one test window is weak evidence. Check several stocks and periods, and include transaction costs.
- The forecast is a model output for learning and research. It is not investment advice.

Possible next steps: add more features (market index, sector ETF, news sentiment), use walk-forward retraining, compare against ARIMA or an LSTM, and model trading costs.

## Files

| File | Purpose |
|---|---|
| `fetch_data.py` | Downloads or loads prices into `data/prices.csv` |
| `model.py` | Features, model, backtest, forecast, and descriptive stats (shared by the app and CLI) |
| `app.py` | Streamlit + Plotly dashboard |
| `predict.py` | Command-line backtest summary (`--out results` saves CSVs) |
| `.streamlit/config.toml` | Dark theme |
| `requirements.txt` | Python dependencies |
| `data/prices.csv` | Price data used by the app and CLI |
| `data/source.txt` | Where the data came from (the app reads this to decide whether to show the demo banner) |

`dashboard.html`, `dashboard_template.html` and `data/dashboard_data.json` are from an earlier Chart.js version. They are no longer used and can be deleted.

## Real-time NSE data with FYERS

The FYERS integration adds three things: real daily NSE history, a live quote panel in the dashboard, and a tick recorder that builds an intraday dataset.

**One-time setup**
1. Create an app at https://myapi.fyers.in/dashboard. Set the redirect URL to `https://127.0.0.1/`.
2. `cp .env.example .env` and fill in `FYERS_APP_ID` and `FYERS_SECRET_KEY`. Never commit `.env`.
3. `pip install -r requirements.txt`

**Every trading morning** (FYERS tokens expire daily)
```bash
python fyers_client.py login        # open the URL, log in, paste the redirected URL
python fetch_data.py --fyers        # download daily NSE candles into data/prices.csv
streamlit run app.py                # dashboard; live quote panel refreshes every 10 s
python live_recorder.py             # optional: record ticks to data/live_ticks.csv (Ctrl+C to stop)
```

Stocks are set by `FYERS_SYMBOLS` in `fetch_data.py` (format `EXCHANGE:SYMBOL-SERIES`, e.g. `NSE:TCS-EQ`). Prices are shown in ₹.

**Limits to know about**
- The live quote panel and recorder only receive data while the NSE is open (09:15–15:30 IST, Mon–Fri). The code does not check exchange holidays.
- The daily model still trains on daily candles. Tick data in `live_ticks.csv` is for building your own intraday dataset. It is not used by the model yet.
- This is research code, not investment advice. Check FYERS's current API terms and rate limits before running it heavily.

**Tests (offline)**: `python -m pytest -q`
