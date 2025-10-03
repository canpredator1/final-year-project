import yfinance as yf
import pandas as pd

def rsi(series, length=14):
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/length, adjust=False).mean()
    rs = avg_gain / (avg_loss.replace(0, pd.NA))
    return 100 - (100 / (1 + rs))

symbol = "NAK"  # change if you like

# 1-minute candles from today; adjusted prices to avoid warnings
df = yf.Ticker(symbol).history(period="1d", interval="1m", auto_adjust=True)

# Compute RSI as a standalone Series (no DataFrame column needed)
close = df["Close"]
rsi_s = rsi(close, 14)

df["SMA20"] = df["Close"].rolling(window=20).mean()
df["EMA20"] = df["Close"].ewm(span=20,adjust=False).mean()
sma = df["SMA20"]
ema = df["EMA20"]

# Last candle that has a valid RSI
last_idx = rsi_s.last_valid_index()
if last_idx is None:    
    raise SystemExit("No RSI yet — need more than 14 valid candles or use a coarser interval (e.g., 5m).")

last_price = float(close.loc[last_idx])
last_rsi   = float(rsi_s.loc[last_idx])

print(f"{symbol} latest data")
print(f"Time:  {last_idx}")
print(f"Close: {last_price:.4f}")
print(f"RSI14: {last_rsi:.2f}")
print(f"SMA20: {sma.loc[last_idx]:.4f}")
print(f"EMA20: {ema.loc[last_idx]:.4f}")
