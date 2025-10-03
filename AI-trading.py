import yfinance as yf

symbol = "NAK"

ticker = yf.Ticker(symbol)

# Get the most recent 1-minute candle
df = ticker.history(period="1d", interval="1m")

# Get the last close price
latest_price = df["Close"].iloc[-1]
latest_time = df.index[-1]

print(f"{symbol} latest price")
print(f"Time: {latest_time}")
print(f"Price: {latest_price:.2f}")
