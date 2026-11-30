from fyers_client import fyers_model, fetch_quotes

fyers = fyers_model()

symbols = [
    "NSE:RELIANCE-EQ",
    "NSE:TCS-EQ",
    "NSE:HDFCBANK-EQ",
    "NSE:INFY-EQ",
    "NSE:ICICIBANK-EQ"
]

quotes = fetch_quotes(fyers, symbols)

print("\n========== FYERS LIVE MARKET QUOTES ==========\n")

for symbol, data in quotes.items():
    print("Stock:", symbol)
    print("Current Price:", data["ltp"])
    print("Change:", data["change"])
    print("Change (%):", data["change_pct"])
    print("Volume:", data["volume"])
    print("-" * 45)