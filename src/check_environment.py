import hashlib
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

def line(label, value):
   print(f"{label:<20}{value}")

# 1. Interpreter: version, location, and whether it is the project's own
line("python", platform.python_version())
line("executable", sys.executable)
in_venv = Path(sys.prefix).resolve() == (ROOT / ".venv").resolve()
line("inside .venv", "yes" if in_venv else "NO, run through uv or activate")

# 2. Packages: import each one and report its version
import numpy as np
import pandas as pd
import matplotlib
import yfinance as yf

matplotlib.use("Agg")
for name, module in [("numpy", np), ("pandas", pd),
                    ("matplotlib", matplotlib), ("yfinance", yf)]:
    line(name, module.__version__)

# 3. Folders: created if absent, so the structure never blocks a run
for folder in (RAW, PROCESSED, RESULTS):
    folder.mkdir(parents=True, exist_ok=True)
line("folders", "data/raw, data/processed, results")

# 4. Raw: a seeded synthetic series stands in for a download.
# Written once, then always read back from disk (the immutability rule).
raw_file = RAW / "synthetic_daily.csv"
if not raw_file.exists():
    rng = np.random.default_rng(2026)
    dates = pd.bdate_range("2016-01-04", periods=2000)
    steps = rng.normal(0.0003, 0.01, len(dates))
    prices = pd.Series(100 * np.exp(np.cumsum(steps)), index=dates,
                       name="Close")
    prices.to_csv(raw_file)
prices = pd.read_csv(raw_file, index_col=0, parse_dates=True)["Close"]

# 5. Processed: returns computed by code, never by hand
returns = prices.pct_change().dropna()
processed_file = PROCESSED / "synthetic_returns.csv"
returns.to_csv(processed_file)

# 6. Results: a figure saved to disk, not shown in a window
import matplotlib.pyplot as plt
equity = (1 + returns).cumprod()
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(equity.index, equity.values, color="black", linewidth=1)
ax.set_title("Environment check: growth of 1 dollar, synthetic series")
ax.set_ylabel("Equity multiple")
fig.savefig(RESULTS / "synthetic_equity.png", dpi=150, bbox_inches="tight")

# 7. Fingerprint: the same inputs and code give the same bytes every run
digest = hashlib.sha256(processed_file.read_bytes()).hexdigest()[:16]
line("processed sha256", digest)
line("figure", "results/synthetic_equity.png")
line("status", "ENVIRONMENT OK" if in_venv else "FIX THE INTERPRETER FIRST")