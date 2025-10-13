import pandas as pd
import numpy as np

INPUT_CSV  = "NAK_1d_1y.csv"                 # must have at least Time, Close (or Adj Close)
OUTPUT_CSV = "prices_with_RSI14_only.csv"
LENGTH = 14
USE_ADJ_CLOSE = False      # set True if your TV chart uses Adj Close
ALT_SOURCE = None          # set to "hlc3" or "ohlc4" if your TV chart uses that source

def rsi_tradingview(close: pd.Series, length: int = 14) -> pd.Series:
    # Wilder's RSI with proper seeding (SMA for first average, then RMA/Wilder)
    c = close.to_numpy(dtype=float)
    n = c.size
    rsi = np.full(n, np.nan)
    if n < length + 1:
        return pd.Series(rsi, index=close.index)

    delta = np.diff(c)
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)

    # initial averages over first `length` deltas (i.e., using closes[0..length])
    avg_gain = gains[:length].mean()
    avg_loss = losses[:length].mean()

    # first RSI at index = length
    rs = np.inf if avg_loss == 0 else (avg_gain / avg_loss)
    rsi[length] = 100.0 - (100.0 / (1.0 + rs))

    # Wilder smoothing for the rest
    for i in range(length + 1, n):
        gain = gains[i - 1]
        loss = losses[i - 1]
        avg_gain = (avg_gain * (length - 1) + gain) / length
        avg_loss = (avg_loss * (length - 1) + loss) / length
        rs = np.inf if avg_loss == 0 else (avg_gain / avg_loss)
        rsi[i] = 100.0 - (100.0 / (1.0 + rs))

    # match TV’s clamping behavior
    rsi = np.clip(rsi, 0.0, 100.0)
    return pd.Series(rsi, index=close.index)

# ---- Read CSV (Time + prices) ----
df = pd.read_csv(INPUT_CSV, parse_dates=["Time"])
df = df.sort_values("Time").reset_index(drop=True)

# choose the exact source to match TV
if ALT_SOURCE == "hlc3":
    if not set(["High","Low","Close"]).issubset(df.columns):
        raise SystemExit("Need High, Low, Close for hlc3.")
    src = (df["High"] + df["Low"] + df["Close"]) / 3.0
elif ALT_SOURCE == "ohlc4":
    if not set(["Open","High","Low","Close"]).issubset(df.columns):
        raise SystemExit("Need OHLC for ohlc4.")
    src = (df["Open"] + df["High"] + df["Low"] + df["Close"]) / 4.0
else:
    if USE_ADJ_CLOSE and "Adj Close" in df.columns:
        src = df["Adj Close"]
    else:
        if "Close" not in df.columns:
            raise SystemExit("CSV must contain 'Close' (or set USE_ADJ_CLOSE=True if you have 'Adj Close').")
        src = df["Close"]

# ---- Compute RSI-14 (TV style) & save only Time/RSI ----
df["RSI14"] = rsi_tradingview(src, LENGTH)
out = df[["Time", "RSI14"]]
out.to_csv(OUTPUT_CSV, index=False)
print(out.tail(10))
