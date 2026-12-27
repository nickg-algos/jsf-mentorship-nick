"""
src/check_flags.py  (Module 3 helper)
Compare every unresolved flag with a second, independent source.

Run after pipeline.py:   uv run python src/check_flags.py

It changes nothing. It prints MATCH, DIFFERENT or NO SOURCE for each flag, and
writes the matches to journal/repair_decisions_draft.csv. Read them, then copy
the lines you agree with into journal/repair_decisions.csv yourself.

Second sources:
  BTC, ETH   Bitstamp, downloaded automatically (our prices are from Coinbase)
  funds      data/raw/crosscheck_<name>.csv, which you save by hand. On nasdaq.com
             open the fund, choose Historical Data, the longest range, Download.
"""

import json
import urllib.request
from datetime import datetime, timezone

import pandas as pd

from pipeline import DECISIONS, END, PROC, RAW, ROOT, START, UNIVERSE, unresolved

BITSTAMP = {"BTC": "btcusd", "ETH": "ethusd"}
DRAFT = DECISIONS.with_name("repair_decisions_draft.csv")
FUND_TOLERANCE = 0.001     # returns may differ by 0.1 percentage points
CRYPTO_TOLERANCE = 0.02    # 2 points: exchanges really do trade at different prices
VOLUME_SPIKE = 3.0         # second source volume must be this many times its usual


def bitstamp(name: str):
    """Daily candles from Bitstamp, saved to raw once with provenance."""
    path = RAW / f"secondsource_{name}.csv"
    if not path.exists():
        rows, start = [], pd.Timestamp(START, tz="UTC")
        stop = pd.Timestamp(END, tz="UTC")
        while start < stop:
            url = (f"https://www.bitstamp.net/api/v2/ohlc/{BITSTAMP[name]}/"
                   f"?step=86400&limit=1000&start={int(start.timestamp())}")
            request = urllib.request.Request(url, headers={"User-Agent": "jsf-mentorship"})
            try:
                with urllib.request.urlopen(request, timeout=30) as reply:
                    page = json.load(reply)["data"]["ohlc"]
            except (OSError, KeyError, ValueError) as err:
                print(f"{name}: Bitstamp download failed ({err})")
                return None
            rows += page
            start += pd.Timedelta(days=1000)
        df = pd.DataFrame(rows)
        df["Date"] = pd.to_datetime(df["timestamp"].astype("int64"), unit="s")
        df = df.rename(columns={"close": "Close", "volume": "Volume"})
        df = df.drop_duplicates("Date").sort_values("Date")
        df[["Date", "Close", "Volume"]].to_csv(path, index=False)
        path.with_suffix(".provenance.txt").write_text(
            f"source: Bitstamp\nendpoint: /api/v2/ohlc/{BITSTAMP[name]}/ step=86400\n"
            f"retrieved_utc: {datetime.now(timezone.utc).isoformat()}\n", encoding="utf-8")
    return read_prices(path)


def read_prices(path):
    """Any CSV with Date and Close (or Nasdaq's Close/Last), Volume optional."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"Close/Last": "Close"})
    number = lambda s: pd.to_numeric(s.astype(str).str.replace(r"[$,]", "", regex=True),
                                     errors="coerce")
    out = pd.DataFrame({"Close": number(df["Close"])})
    out["Volume"] = number(df["Volume"]) if "Volume" in df else float("nan")
    out.index = pd.DatetimeIndex(pd.to_datetime(df["Date"])).normalize()
    return out.sort_index()


def second_source(name: str):
    if name in BITSTAMP:
        return bitstamp(name), "Bitstamp"
    path = RAW / f"crosscheck_{name}.csv"
    return (read_prices(path) if path.exists() else None), "second source file"


def check(row, ours: pd.DataFrame, other: pd.DataFrame, tolerance: float):
    """One flagged row. Returns (verdict, what was compared)."""
    day = row["session"]
    i = ours.index.get_loc(day)
    if i == 0 or day not in other.index:
        return "NO SOURCE", "that date is not in the second source"
    before = ours.index[i - 1]
    good, notes = [], []

    if row["flag_outlier"]:
        if before not in other.index:
            return "NO SOURCE", f"{before.date()} is not in the second source"
        a = ours.at[day, "traded_close"] / ours.at[before, "traded_close"] - 1
        b = other.at[day, "Close"] / other.at[before, "Close"] - 1
        good.append(abs(a - b) <= tolerance)
        notes.append(f"move ours {a:+.2%} theirs {b:+.2%}")

    if row["flag_stale"]:
        a, b = ours.at[day, "traded_close"], other.at[day, "Close"]
        good.append(abs(a / b - 1) <= tolerance)
        notes.append(f"close ours {a:.2f} theirs {b:.2f}")

    if row["flag_volume"]:
        usual = other["Volume"].rolling(20, min_periods=5).median().get(day)
        if pd.isna(usual) or usual == 0:
            return "NO SOURCE", "no volume in the second source"
        times = other.at[day, "Volume"] / usual
        good.append(times >= VOLUME_SPIKE)
        notes.append(f"their volume was {times:.1f}x usual")

    if not good:
        return "NO SOURCE", "look at this one by hand"
    return ("MATCH" if all(good) else "DIFFERENT"), " and ".join(notes)


def main() -> None:
    draft, counts = [], {"MATCH": 0, "DIFFERENT": 0, "NO SOURCE": 0}
    for name in UNIVERSE:
        df = pd.read_parquet(PROC / f"{name}_daily.parquet")
        todo = unresolved(df)
        if todo.empty:
            continue
        other, label = second_source(name)
        ours = df.set_index("session")
        tolerance = CRYPTO_TOLERANCE if name in BITSTAMP else FUND_TOLERANCE
        for _, row in todo.iterrows():
            if other is None:
                verdict, note = "NO SOURCE", f"save data/raw/crosscheck_{name}.csv or look by hand"
            else:
                verdict, note = check(row, ours, other, tolerance)
            counts[verdict] += 1
            day = row["session"].date()
            print(f"{name:4} {day}  {verdict:9}  {note}")
            if verdict == "MATCH":
                draft.append(f"{name},{day},real,,checked against {label}: {note}")
    DRAFT.write_text("\n".join(["name,session,action,value,reason", *draft]) + "\n",
                     encoding="utf-8")
    print(f"\n{counts['MATCH']} match, {counts['DIFFERENT']} different, "
          f"{counts['NO SOURCE']} with no source")
    print(f"matches drafted in {DRAFT.relative_to(ROOT)}: read them, then copy the ones "
          f"you agree with into {DECISIONS.name}")


if __name__ == "__main__":
    main()
