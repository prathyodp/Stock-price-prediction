"""
Record FYERS live ticks to data/live_ticks.csv while the market is open.

Usage:
  python live_recorder.py                       # all symbols in fetch_data.FYERS_SYMBOLS
  python live_recorder.py NSE:TCS-EQ NSE:INFY-EQ
Press Ctrl+C to stop. Each row: timestamp (IST), symbol, last traded price, volume traded today.

Needs a valid token: run `python fyers_client.py login` first.
"""
import csv
import sys
import time
from pathlib import Path

from fetch_data import FYERS_SYMBOLS
from fyers_client import is_market_open, now_ist, start_tick_stream

OUT = Path(__file__).parent / "data" / "live_ticks.csv"
FIELDS = ["timestamp", "symbol", "ltp", "volume"]


def record(symbols: list[str]) -> None:
    OUT.parent.mkdir(exist_ok=True)
    is_new = not OUT.exists()
    with OUT.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()

        def on_tick(msg: dict) -> None:
            writer.writerow({
                "timestamp": now_ist().isoformat(timespec="seconds"),
                "symbol": msg["symbol"],
                "ltp": msg["ltp"],
                "volume": msg.get("vol_traded_today"),
            })
            fh.flush()  # ticks are low volume; flush each one so nothing is lost on a crash

        print(f"Recording {', '.join(symbols)} -> {OUT}")
        if not is_market_open():
            print("Note: the NSE market is currently closed, so no ticks will arrive until 09:15 IST.")
        start_tick_stream(symbols, on_tick)
        try:
            while True:  # the websocket runs in a background thread
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    record(sys.argv[1:] or FYERS_SYMBOLS)
