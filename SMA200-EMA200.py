import pandas as pd

INPUT_CSV  = "NAK_5m_1mo.csv"                 # source file
OUTPUT_CSV = "NAK_Time_Close_SMAEMA_Bias.csv" # output file

# Read & prep
df = pd.read_csv(INPUT_CSV, parse_dates=["Time"])
df = df.sort_values("Time").reset_index(drop=True)

# 200-period moving averages
df["SMA200"] = df["Close"].rolling(window=200, min_periods=200).mean()
df["EMA200"] = df["Close"].ewm(span=200, adjust=False, min_periods=200).mean()

# Bias rules:
# - Up      if Close > EMA200 and Close > SMA200
# - Down    if Close < EMA200 and Close < SMA200
# - Sideways otherwise (whipsaw/choppy)
price_above_both = (df["Close"] > df["EMA200"]) & (df["Close"] > df["SMA200"])
price_below_both = (df["Close"] < df["EMA200"]) & (df["Close"] < df["SMA200"])

df["Bias"] = "Sideways"
df.loc[price_above_both, "Bias"] = "Up"
df.loc[price_below_both, "Bias"] = "Down"

# Keep ONLY requested columns (Time, Close, MAs, Bias)
out = df[["Time", "Close", "SMA200", "EMA200", "Bias"]]

# Optional: drop rows before MAs are valid
# out = out.dropna(subset=["SMA200", "EMA200"])

# Save
out.to_csv(OUTPUT_CSV, index=False)

# Peek
print(out.tail())
