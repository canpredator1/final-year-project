import yfinance as yf
import pandas as pd
from datetime import datetime
from pathlib import Path

# ----------------- SETTINGS -----------------
symbol = "NAK"  # e.g. "AAPL", "SPY", "BTC-USD"
csv_file = f"{symbol}_live_data.csv"

# ----------------- FETCH LATEST DATA -----------------
ticker = yf.Ticker(symbol)
info = ticker.fast_info  # Fast snapshot of current data

# ----------------- EXTRACT -----------------
data = {
    "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "Price": info["last_price"],
    "Open": info["open"],
    "High": info["day_high"],
    "Low": info["day_low"],
    "Volume": info["last_volume"],
}

# ----------------- SAVE TO CSV -----------------
df = pd.DataFrame([data])

# If file exists → append (without headers)
if Path(csv_file).exists():
    df.to_csv(csv_file, mode='a', index=False, header=False)
else:
    df.to_csv(csv_file, index=False)

print(f"✅ Snapshot saved to: {Path(csv_file).resolve()}")
print(df.to_string(index=False))
