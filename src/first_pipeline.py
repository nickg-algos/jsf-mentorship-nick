import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
for p in (RAW, PROCESSED, RESULTS):
    p.mkdir(parents=True, exist_ok=True)

TICKER = "SPY"

# 1. Acquire: download once, store raw, reload from disk after
raw_file = RAW / f"{TICKER}_daily.csv"
if not raw_file.exists():
    data = yf.download(TICKER, start="2010-01-01", auto_adjust=True)
    data.to_csv(raw_file)
prices = pd.read_csv(raw_file, index_col=0, parse_dates=True)

# 2. Transform: simple returns
close = prices["Close"].astype(float)
returns = close.pct_change().dropna()
returns.to_csv(PROCESSED / f"{TICKER}_returns.csv")

# 3. Summarize
arith_mean_ann = returns.mean() * 252
vol_ann = returns.std() * (252 ** 0.5)
geo_approx = arith_mean_ann - 0.5 * vol_ann ** 2
print(f"Arithmetic mean (annualized): {arith_mean_ann:.2%}")
print(f"Volatility (annualized):      {vol_ann:.2%}")
print(f"Geometric approx (annualized): {geo_approx:.2%}")

# 4. Visualize: save, don't show
equity = (1 + returns).cumprod()
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(equity.index, equity.values, color="black", linewidth=1)
ax.set_title(f"{TICKER}: growth of 1 dollar")
ax.set_ylabel("Equity multiple")
fig.savefig(RESULTS / f"{TICKER}_equity.png", dpi=150, bbox_inches="tight")
print(f"Saved figure to {RESULTS}")