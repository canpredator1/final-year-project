import pandas as pd

INPUT_CSV  = "NAK_5m_1mo.csv"
OUTPUT_CSV = "NAK_BB_withSignals.csv"

# --- Read & prep ---
df = pd.read_csv(INPUT_CSV, parse_dates=["Time"])
df = df.sort_values("Time").reset_index(drop=True)

# --- Bollinger Bands (20, 2σ) ---
period = 20
mult   = 2.0

close = df["Close"]
df["SMA20"] = close.rolling(period, min_periods=period).mean()
df["STD20"] = close.rolling(period, min_periods=period).std(ddof=0)
df["BB_Upper"] = df["SMA20"] + mult * df["STD20"]
df["BB_Lower"] = df["SMA20"] - mult * df["STD20"]

# %B and Bandwidth
width = df["BB_Upper"] - df["BB_Lower"]
df["BB_percentB"]   = (close - df["BB_Lower"]) / width
df["BB_bandwidth"]  = width / df["SMA20"]

# --- Squeeze flag ---
# Mark a squeeze when Bandwidth is below its rolling 20th percentile over the last 120 bars.
roll_window = 120
quantile_thr = 0.20
bw_q = df["BB_bandwidth"].rolling(roll_window, min_periods=roll_window).quantile(quantile_thr)
df["IsSqueeze"] = (df["BB_bandwidth"] <= bw_q).astype(int)

# --- Signals ---
# Mean-Reversion Short: previously closed above upper band, now closes back inside (<= upper).
prev_out_upper = close.shift(1) > df["BB_Upper"].shift(1)
back_inside    = close <= df["BB_Upper"]
df["MR_Short"] = (prev_out_upper & back_inside).astype(int)

# Trend-Continuation Long: closes above upper band AND EMA20 is rising
df["EMA20"] = close.ewm(span=20, adjust=False, min_periods=period).mean()
ema_rising  = df["EMA20"] > df["EMA20"].shift(1)
df["Trend_Long"] = ((close > df["BB_Upper"]) & ema_rising).astype(int)

# (Optional) You can also add the mirror short:
# df["Trend_Short"] = ((close < df["BB_Lower"]) & (df["EMA20"] < df["EMA20"].shift(1))).astype(int)

# --- Save a clean output ---
out_cols = [
    "Time", "Close",
    "SMA20", "BB_Upper", "BB_Lower",
    "BB_percentB", "BB_bandwidth",
    "IsSqueeze", "MR_Short", "Trend_Long"
]
df[out_cols].to_csv(OUTPUT_CSV, index=False)
print(df[out_cols].tail())
