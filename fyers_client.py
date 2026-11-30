"""
FYERS API Client
Authentication, historical data, live quotes and WebSocket streaming.
"""

from __future__ import annotations

import json
import os
import sys
import time as time_module

from datetime import date, datetime, time, timedelta
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo

import pandas as pd


# ==========================================================
# CONFIGURATION
# ==========================================================

HERE = Path(__file__).parent

ENV_FILE = HERE / ".env"

TOKEN_FILE = HERE / "data" / "fyers_token.json"

IST = ZoneInfo("Asia/Kolkata")

MAX_DAYS_PER_REQUEST = 365

# FYERS Standard plan: maximum 5 requests per second.
# Use a safe interval between REST API requests.
API_REQUEST_INTERVAL = 1.1

MAX_RETRIES = 5

HISTORY_COLS = [
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume"
]

MARKET_OPEN = time(9, 15)

MARKET_CLOSE = time(15, 30)


# ==========================================================
# TIME HELPERS
# ==========================================================

def now_ist() -> datetime:

    return datetime.now(IST)


def today_ist() -> date:

    return now_ist().date()


def is_market_open(ts: datetime | None = None) -> bool:

    ts = ts or now_ist()

    return (
        ts.weekday() < 5
        and MARKET_OPEN <= ts.time() <= MARKET_CLOSE
    )


# ==========================================================
# ENVIRONMENT VARIABLES
# ==========================================================

def _load_env() -> dict:

    env = dict(os.environ)

    if ENV_FILE.exists():

        for line in ENV_FILE.read_text(
            encoding="utf-8"
        ).splitlines():

            line = line.strip()

            if (
                line
                and not line.startswith("#")
                and "=" in line
            ):

                key, value = line.split("=", 1)

                # Values in .env override process environment.
                env[key.strip()] = (
                    value.strip().strip('"').strip("'")
                )

    return env


def credentials() -> tuple[str, str, str]:

    env = _load_env()

    app_id = env.get(
        "FYERS_APP_ID", ""
    ).strip()

    secret = env.get(
        "FYERS_SECRET_KEY", ""
    ).strip()

    redirect = env.get(
        "FYERS_REDIRECT_URI",
        "https://trade.fyers.in/api-login/redirect-uri/index.html"
    ).strip()

    if not app_id or not secret:

        raise RuntimeError(
            "Missing FYERS credentials. Check your .env file."
        )

    if (
        "YOUR" in app_id.upper()
        or "YOUR" in secret.upper()
        or "PASTE" in secret.upper()
    ):

        raise RuntimeError(
            "Replace placeholder credentials in .env "
            "with your actual FYERS App ID and Secret ID."
        )

    return app_id, secret, redirect


# ==========================================================
# AUTHENTICATION
# ==========================================================

def extract_auth_code(user_input: str) -> str | None:

    user_input = (
        user_input.strip().strip('"').strip("'")
    )

    # Complete redirected URL.

    if user_input.startswith(("http://", "https://")):

        parsed = urlparse(user_input)

        params = parse_qs(parsed.query)

        return params.get(
            "auth_code", [None]
        )[0]

    # auth_code=value

    if user_input.startswith("auth_code="):

        return (
            user_input.split("=", 1)[1]
            .split("&")[0]
        )

    # Raw authorization code.

    if user_input and " " not in user_input:

        return user_input

    return None


def login_interactive() -> None:

    from fyers_apiv3 import fyersModel

    app_id, secret, redirect = credentials()

    session = fyersModel.SessionModel(

        client_id=app_id,

        secret_key=secret,

        redirect_uri=redirect,

        response_type="code",

        grant_type="authorization_code",

        state="dashboard"
    )

    print("\n1. Open this URL in your browser:\n")

    login_url = session.generate_authcode()

    print(login_url)

    print("\n2. Log in to FYERS and approve your application.")

    print("\n3. Copy either:")

    print("   - Complete redirected URL")

    print("   - Authorization code")

    user_input = input(
        "\nPaste URL or authorization code here: "
    ).strip()

    auth_code = extract_auth_code(user_input)

    if not auth_code:

        raise SystemExit(
            "Could not find authorization code. Try again."
        )

    print("\nAuthorization code received.")

    session.set_token(auth_code)

    response = session.generate_token()

    if (
        not isinstance(response, dict)
        or response.get("s") != "ok"
        or not response.get("access_token")
    ):

        raise SystemExit(
            "FYERS token generation failed. "
            "Please check your credentials and authorization."
        )

    access_token = response["access_token"]

    TOKEN_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    TOKEN_FILE.write_text(
        json.dumps({
            "access_token": access_token,
            "date": str(today_ist())
        }),
        encoding="utf-8"
    )

    print("\n================================")

    print("FYERS AUTHENTICATION SUCCESSFUL")

    print("================================")

    print(f"Token saved to: {TOKEN_FILE}")

    print("Token date:", today_ist())


# ==========================================================
# SAVED TOKEN
# ==========================================================

def saved_token() -> str:

    if not TOKEN_FILE.exists():

        raise RuntimeError(
            "No FYERS token found. "
            "Run: python fyers_client.py login"
        )

    info = json.loads(
        TOKEN_FILE.read_text(encoding="utf-8")
    )

    if info.get("date") != str(today_ist()):

        raise RuntimeError(
            "FYERS token expired. "
            "Please login again."
        )

    token = info.get("access_token")

    if not token:

        raise RuntimeError(
            "Access token missing. Please login again."
        )

    return token


# ==========================================================
# FYERS REST CLIENT
# ==========================================================

def fyers_model():

    from fyers_apiv3 import fyersModel

    app_id, _, _ = credentials()

    return fyersModel.FyersModel(

        client_id=app_id,

        is_async=False,

        token=saved_token(),

        log_path=""
    )


# ==========================================================
# API RATE LIMIT HANDLER
# ==========================================================

def api_request_with_retry(request_function, *args, **kwargs):
    """
    Execute a FYERS API request with rate-limit protection.

    Retries error -360 automatically.
    """

    for attempt in range(MAX_RETRIES):

        # Stay safely below the Standard plan request limit.
        time_module.sleep(API_REQUEST_INTERVAL)

        response = request_function(
            *args,
            **kwargs
        )

        if not isinstance(response, dict):

            raise RuntimeError(
                f"Unexpected FYERS API response: {response}"
            )

        if response.get("s") == "ok":

            return response

        if response.get("code") == -360:

            wait_time = 2 ** attempt

            print(
                f"FYERS rate limit reached. "
                f"Retrying in {wait_time} seconds "
                f"(attempt {attempt + 1}/{MAX_RETRIES})..."
            )

            time_module.sleep(wait_time)

            continue

        raise RuntimeError(
            f"FYERS API request failed: {response}"
        )

    raise RuntimeError(
        "FYERS API rate limit retry attempts exhausted."
    )


# ==========================================================
# HISTORICAL DATA
# ==========================================================

def fetch_history(
    fyers,
    symbol: str,
    start: date,
    end: date,
    resolution: str = "1D"
) -> pd.DataFrame:

    frames = []

    current = start

    while current <= end:

        chunk_end = min(
            current + timedelta(
                days=MAX_DAYS_PER_REQUEST - 1
            ),
            end
        )

        request_data = {

            "symbol": symbol,

            "resolution": resolution,

            "date_format": "1",

            "range_from": current.isoformat(),

            "range_to": chunk_end.isoformat(),

            "cont_flag": "1"
        }

        response = api_request_with_retry(
            fyers.history,
            data=request_data
        )

        candles = response.get("candles", [])

        if candles:

            chunk = pd.DataFrame(

                candles,

                columns=[
                    "epoch",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume"
                ]
            )

            frames.append(chunk)

        current = chunk_end + timedelta(days=1)

    if not frames:

        return pd.DataFrame(
            columns=HISTORY_COLS
        )

    df = pd.concat(
        frames,
        ignore_index=True
    )

    local = (

        pd.to_datetime(
            df["epoch"],
            unit="s",
            utc=True
        )

        .dt.tz_convert(IST)

        .dt.tz_localize(None)
    )

    df["date"] = local.dt.normalize()

    df = (

        df.drop(columns="epoch")

        .drop_duplicates("date")

        .sort_values("date")
    )

    return df[
        HISTORY_COLS
    ].reset_index(drop=True)


# ==========================================================
# LIVE QUOTES
# ==========================================================

def fetch_quotes(fyers, symbols: list[str]) -> dict:

    if not symbols:

        return {}

    response = api_request_with_retry(
        fyers.quotes,
        data={
            "symbols": ",".join(symbols)
        }
    )

    output = {}

    for item in response.get("d", []):

        value = item.get("v", {})

        output[item.get("n")] = {

            "ltp": value.get("lp"),

            "change": value.get("ch"),

            "change_pct": value.get("chp"),

            "open": value.get("open_price"),

            "high": value.get("high_price"),

            "low": value.get("low_price"),

            "prev_close": value.get("prev_close_price"),

            "volume": value.get("volume"),

            "as_of": now_ist()
        }

    return output


# ==========================================================
# LIVE WEBSOCKET
# ==========================================================

def start_tick_stream(
    symbols: list[str],
    on_tick,
    log_path: str = ""
):

    from fyers_apiv3.FyersWebsocket import data_ws

    app_id, _, _ = credentials()

    socket = None

    def on_connect():

        print("FYERS WebSocket connected.")

        socket.subscribe(

            symbols=symbols,

            data_type="SymbolUpdate"
        )

    def on_message(message):

        if (

            isinstance(message, dict)

            and "symbol" in message

            and "ltp" in message
        ):

            on_tick(message)

    socket = data_ws.FyersDataSocket(

        access_token=f"{app_id}:{saved_token()}",

        log_path=log_path,

        litemode=False,

        write_to_file=False,

        reconnect=True,

        on_connect=on_connect,

        on_close=lambda *args: print(
            "WebSocket closed:", args
        ),

        on_error=lambda *args: print(
            "WebSocket error:", args
        ),

        on_message=on_message
    )

    socket.connect()

    return socket


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    if (
        len(sys.argv) > 1
        and sys.argv[1] == "login"
    ):

        login_interactive()

    else:

        print(
            "Usage: python fyers_client.py login"
        )