import pandas as pd

INPUT_CSV  = "NAK_1d_1y.csv"             # needs: Time, High, Low, Close
OUTPUT_CSV = "prices_ATR14_trend.csv"
ATR_LEN = 14
EPS = 1e-6   # tiny threshold for "Flat"

# Read & sort
df = pd.read_csv(INPUT_CSV, parse_dates=["Time"]).sort_values("Time").reset_index(drop=True)

# True Range and ATR(14) (RMA ≈ Wilder)
pc = df["Close"].shift(1)
TR = pd.concat([
    df["High"] - df["Low"],
    (df["High"] - pc).abs(),
    (df["Low"]  - pc).abs()
], axis=1).max(axis=1)
ATR14 = TR.ewm(alpha=1/ATR_LEN, adjust=False, min_periods=ATR_LEN).mean()

# Volatility trend vs previous bar
dATR = ATR14.diff()
VolTrend = pd.Series("Flat", index=df.index)
VolTrend[dATR >  EPS] = "Up"
VolTrend[dATR < -EPS] = "Down"

# Save minimal output: Time, ATR14, VolTrend
out = pd.DataFrame({"Time": df["Time"], "ATR14": ATR14, "VolTrend": VolTrend})
out.to_csv(OUTPUT_CSV, index=False)

print(out.tail())
