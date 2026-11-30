"""Offline tests for the FYERS helpers (no network, no token needed). Run: python -m pytest -q"""
from datetime import date, datetime, timedelta

import pandas as pd

import fyers_client as fc


class FakeFyers:
    """Mimics the response shapes of fyers_apiv3.FyersModel.history() and quotes()."""

    def __init__(self):
        self.calls = []

    def history(self, data):
        self.calls.append(data)
        start = date.fromisoformat(data["range_from"])
        # One daily candle per weekday, epoch = 00:00 IST expressed in UTC seconds (previous day 18:30 UTC).
        candles = []
        d = start
        end = date.fromisoformat(data["range_to"])
        while d <= end:
            if d.weekday() < 5:
                ist_midnight = datetime(d.year, d.month, d.day, tzinfo=fc.IST)
                candles.append([int(ist_midnight.timestamp()), 100, 110, 90, 105, 1000])
            d += timedelta(days=1)
        return {"s": "ok", "candles": candles} if candles else {"s": "no_data"}

    def quotes(self, data):
        syms = data["symbols"].split(",")
        return {"s": "ok", "d": [{"n": s, "s": "ok", "v": {
            "lp": 1234.5, "ch": 10.0, "chp": 0.82, "open_price": 1220, "high_price": 1240,
            "low_price": 1215, "prev_close_price": 1224.5, "volume": 5555}} for s in syms]}


def test_history_chunks_and_uses_ist_dates():
    f = FakeFyers()
    df = fc.fetch_history(f, "NSE:TCS-EQ", date(2020, 1, 1), date(2021, 6, 30))
    assert len(f.calls) == 2  # 547 days -> one 365-day chunk + one remainder
    assert f.calls[0]["resolution"] == "1D" and f.calls[0]["date_format"] == "1"
    assert list(df.columns) == fc.HISTORY_COLS
    assert df["date"].is_monotonic_increasing and df["date"].is_unique
    # IST midnight must map to the same calendar day, not the previous one
    assert df["date"].iloc[0] == pd.Timestamp("2020-01-01")
    assert df["date"].dt.weekday.max() < 5


def test_history_no_data_returns_empty_frame():
    class Empty:
        def history(self, data):
            return {"s": "no_data"}
    df = fc.fetch_history(Empty(), "NSE:X-EQ", date(2020, 1, 1), date(2020, 1, 5))
    assert df.empty and list(df.columns) == fc.HISTORY_COLS


def test_quotes_are_normalised():
    q = fc.fetch_quotes(FakeFyers(), ["NSE:TCS-EQ"])["NSE:TCS-EQ"]
    assert q["ltp"] == 1234.5 and q["change_pct"] == 0.82 and q["prev_close"] == 1224.5


def test_market_hours():
    assert fc.is_market_open(datetime(2026, 11, 19, 10, 0, tzinfo=fc.IST))       # Thu 10:00
    assert not fc.is_market_open(datetime(2026, 11, 19, 16, 0, tzinfo=fc.IST))   # after close
    assert not fc.is_market_open(datetime(2026, 11, 21, 10, 0, tzinfo=fc.IST))   # Saturday
