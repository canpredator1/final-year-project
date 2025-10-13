import yfinance as yf
import pandas as pd



df = pd.read_csv("NAK_5m_1mo.csv", parse_dates=["Time"])
df = df.sort_values("Time")
df['EMA12']  =  df['Close'].ewm(span=12, adjust=False).mean()
df['EMA26'] =  df['Close'].ewm(span=26, adjust=False).mean()
df['MACD'] = df['EMA12'] - df['EMA26']
last_row= df.iloc[-1]
df["Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
df["Hist"]   = df["MACD"] - df["Signal"]
df_filterd = df[["Time","Close","MACD","Signal","Hist"]]
df_filterd.to_csv("NAK_with_MACD.csv",index=False)
print(df[["Time","Close","MACD","Signal","Hist"]].tail())
