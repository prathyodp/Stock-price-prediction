"""
Stock Price Prediction - Historical Data Downloader

Usage:
    python fetch_data.py --fyers
    python fetch_data.py --fyers --tickers NSE:TCS-EQ NSE:INFY-EQ
    python fetch_data.py
    python fetch_data.py --demo
    python fetch_data.py --csv mine.csv

FYERS Standard plan:
    Daily historical data: Up to 5 years
    Intraday historical data: Up to 1 year
"""

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


# ==========================================================
# CONFIGURATION
# ==========================================================

YAHOO_TICKERS = [
    "AAPL",
    "MSFT",
    "GOOGL",
    "AMZN",
    "NVDA"
]

FYERS_SYMBOLS = [
    "NSE:RELIANCE-EQ",
    "NSE:TCS-EQ",
    "NSE:HDFCBANK-EQ",
    "NSE:INFY-EQ",
    "NSE:ICICIBANK-EQ"
]

HISTORICAL_YEARS = 5

# Keep a small buffer inside the five-year limit.
YAHOO_START = "2020-01-01"
DEMO_END = "2026-11-12"

DATA_DIR = Path(__file__).parent / "data"

COLS = [
    "date",
    "ticker",
    "open",
    "high",
    "low",
    "close",
    "volume"
]

IST = ZoneInfo("Asia/Kolkata")


# ==========================================================
# DATE FUNCTIONS
# ==========================================================

def today_ist():
    return datetime.now(IST).date()


def fyers_start_date():
    """
    Calculate a safe starting date within FYERS'
    five-year daily historical data limit.
    """

    today = today_ist()

    try:
        start = today.replace(
            year=today.year - HISTORICAL_YEARS
        )
    except ValueError:
        start = today.replace(
            year=today.year - HISTORICAL_YEARS,
            day=28
        )

    # Small buffer to avoid boundary rejection.
    return start + timedelta(days=2)


# ==========================================================
# FYERS HISTORICAL DATA
# ==========================================================

def from_fyers(symbols):

    from fyers_client import fetch_history, fyers_model

    # Create FYERS API connection.
    fyers = fyers_model()

    frames = []

    start = fyers_start_date()
    end = today_ist()

    print(f"Historical start date: {start}")
    print(f"Historical end date: {end}")
    print()

    for symbol in symbols:

        print(f"Downloading {symbol} from FYERS...")

        try:

            df = fetch_history(
                fyers,
                symbol,
                start,
                end,
                resolution="1D"
            )

            if df.empty:
                print(f"WARNING: No data available for {symbol}")
                continue

            df = df.copy()

            df["ticker"] = symbol

            df = df[COLS]

            frames.append(df)

            print(
                f"SUCCESS: {symbol} - "
                f"{len(df):,} daily candles"
            )

        except Exception as error:

            print(f"ERROR: {symbol}: {error}")

    if not frames:

        raise SystemExit(
            "\nNo data downloaded from FYERS.\n"
            "Check your API access, token, permissions and symbols."
        )

    return pd.concat(
        frames,
        ignore_index=True
    )


# ==========================================================
# YAHOO FINANCE DATA
# ==========================================================

def from_yahoo(tickers):

    import yfinance as yf

    frames = []

    start = YAHOO_START
    end = (today_ist() + timedelta(days=1)).isoformat()

    for ticker in tickers:

        print(f"Downloading {ticker} from Yahoo Finance...")

        raw = yf.download(
            ticker,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False
        )

        if raw.empty:

            print(f"WARNING: No data for {ticker}")
            continue

        if isinstance(raw.columns, pd.MultiIndex):

            raw.columns = raw.columns.get_level_values(0)

        df = raw.reset_index()

        df.columns = [
            str(column).lower()
            for column in df.columns
        ]

        df["ticker"] = ticker

        frames.append(df[COLS])

    if not frames:

        raise SystemExit("No Yahoo Finance data downloaded.")

    return pd.concat(
        frames,
        ignore_index=True
    )


# ==========================================================
# DEMO DATA
# ==========================================================

def demo(tickers):

    """
    Generate synthetic prices for testing.
    These are NOT real market prices.
    """

    rng = np.random.default_rng(42)

    dates = pd.bdate_range(
        YAHOO_START,
        DEMO_END
    )

    n = len(dates)

    frames = []

    for i, ticker in enumerate(tickers):

        mu = 0.0004 + 0.0001 * i
        sigma = 0.012 + 0.002 * i

        returns = rng.normal(mu, sigma, n)

        close = (
            100 * (1 + i)
            * np.exp(np.cumsum(returns))
        )

        open_price = (
            np.r_[close[0], close[:-1]]
            * (1 + rng.normal(0, 0.003, n))
        )

        high = (
            np.maximum(open_price, close)
            * (1 + np.abs(rng.normal(0, 0.005, n)))
        )

        low = (
            np.minimum(open_price, close)
            * (1 - np.abs(rng.normal(0, 0.005, n)))
        )

        volume = rng.integers(
            2_000_000,
            9_000_000,
            n
        )

        frames.append(
            pd.DataFrame({
                "date": dates,
                "ticker": ticker,
                "open": open_price,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume
            })
        )

    return pd.concat(
        frames,
        ignore_index=True
    )


# ==========================================================
# CSV INPUT
# ==========================================================

def from_csv(filepath):

    path = Path(filepath)

    if not path.exists():

        raise SystemExit(
            f"CSV file not found: {filepath}"
        )

    df = pd.read_csv(path)

    df.columns = [
        str(column).lower()
        for column in df.columns
    ]

    missing = [
        column
        for column in COLS
        if column not in df.columns
    ]

    if missing:

        raise SystemExit(
            f"Missing CSV columns: {missing}"
        )

    return df[COLS].copy()


# ==========================================================
# DATA CLEANING
# ==========================================================

def clean_data(df):

    df = df.copy()

    df.columns = [
        str(column).lower()
        for column in df.columns
    ]

    df = df[COLS].copy()

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    if df["date"].dt.tz is not None:

        df["date"] = (
            df["date"]
            .dt.tz_localize(None)
        )

    numeric_columns = [
        "open",
        "high",
        "low",
        "close",
        "volume"
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=["date", "ticker", "close"]
    )

    df = df.drop_duplicates(
        subset=["ticker", "date"],
        keep="last"
    )

    df = df.sort_values(
        ["ticker", "date"]
    )

    return df.reset_index(drop=True)


# ==========================================================
# SAVE DATA
# ==========================================================

def save_data(df, source):

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = DATA_DIR / "prices.csv"

    source_file = DATA_DIR / "source.txt"

    df.to_csv(
        output_file,
        index=False
    )

    source_file.write_text(
        source,
        encoding="utf-8"
    )

    print("\n" + "=" * 50)
    print("DATA DOWNLOAD COMPLETED")
    print("=" * 50)

    print(f"Total rows: {len(df):,}")

    print(
        f"Total stocks: {df['ticker'].nunique()}"
    )

    print(
        f"Date range: "
        f"{df['date'].min():%Y-%m-%d} to "
        f"{df['date'].max():%Y-%m-%d}"
    )

    print(f"Data source: {source}")

    print(f"Saved to: {output_file}")

    print("=" * 50)


# ==========================================================
# MAIN PROGRAM
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description="Stock Price Prediction Data Downloader"
    )

    parser.add_argument(
        "--fyers",
        action="store_true",
        help="Download historical NSE data from FYERS"
    )

    parser.add_argument(
        "--csv",
        help="Load data from CSV"
    )

    parser.add_argument(
        "--demo",
        action="store_true",
        help="Generate synthetic demonstration data"
    )

    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Stock symbols"
    )

    args = parser.parse_args()

    if sum([args.fyers, bool(args.csv), args.demo]) > 1:

        parser.error(
            "Choose only one data source: --fyers, --csv or --demo"
        )

    # FYERS
    if args.fyers:

        print("\nConnecting to FYERS API...")

        symbols = args.tickers or FYERS_SYMBOLS

        df = from_fyers(symbols)

        source = (
            f"FYERS API - Daily Historical Data "
            f"({today_ist()})"
        )

    # DEMO
    elif args.demo:

        print("\nGenerating demonstration data...")

        tickers = args.tickers or YAHOO_TICKERS

        df = demo(tickers)

        source = (
            "DEMO - Synthetic data, NOT real market prices"
        )

    # CSV
    elif args.csv:

        print("\nLoading CSV data...")

        df = from_csv(args.csv)

        source = f"CSV file: {args.csv}"

    # YAHOO
    else:

        print("\nDownloading from Yahoo Finance...")

        tickers = args.tickers or YAHOO_TICKERS

        df = from_yahoo(tickers)

        source = (
            "Yahoo Finance - Dividend/split adjusted"
        )

    # Clean data
    df = clean_data(df)

    if df.empty:

        raise SystemExit(
            "No valid stock data available."
        )

    # Enforce FYERS date limit
    if args.fyers:

        df = df[
            df["date"] >= pd.Timestamp(fyers_start_date())
        ]

    elif args.demo:

        df = df[
            df["date"] <= pd.Timestamp(DEMO_END)
        ]

    if df.empty:

        raise SystemExit(
            "No records remain after applying the date filter."
        )

    # Save output
    save_data(
        df,
        source
    )


if __name__ == "__main__":

    main()