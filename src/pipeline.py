"""
src/pipeline.py  (Module 3)
Ingest, validate, clean, align and store daily prices for a small universe.

Run from the repository root:   uv run python src/pipeline.py

What it does, in order:
  1. ingest    download once, save an untouched copy in data/raw with provenance
  2. validate  stop on broken data, log every calendar gap
  3. clean     flag suspicious rows, apply only logged repairs
  4. align     put every market on one UTC clock
  5. store     write data/processed and a cleaning report

Nothing is changed silently: every altered row has a log line and a flag.
"""

import json
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
REPORTS = ROOT / "results" / "cleaning_reports"
DECISIONS = ROOT / "journal" / "repair_decisions.csv"

# ---------------------------------------------------------------- settings
START = "2018-01-01"
END = "2026-12-01"       # not included. Fixed, so every rerun covers the same days
Z_THRESHOLD = 8.0        # robust z-score flag level
STALE_RUN = 3            # this many equal closes in a row is suspicious
VOLUME_MULT = 10.0       # flag volume above this x the 20-day median
CLOCK = "XNYS"           # the shared clock for align(): New York closes

# name: source, symbol at that source, trading calendar, what it is
UNIVERSE = {
    "SPY": ("yfinance", "SPY", "XNYS", "SPDR S&P 500 ETF"),
    "QQQ": ("yfinance", "QQQ", "XNYS", "Invesco QQQ, Nasdaq-100 ETF"),
    "TLT": ("yfinance", "TLT", "XNYS", "iShares 20+ Year Treasury Bond ETF"),
    "GLD": ("yfinance", "GLD", "XNYS", "SPDR Gold Shares"),
    "STW": ("yfinance", "STW.AX", "XASX", "SPDR S&P/ASX 200 ETF"),
    "BTC": ("coinbase", "BTC-USD", "24/7", "Bitcoin in US dollars on Coinbase"),
    "ETH": ("coinbase", "ETH-USD", "24/7", "Ether in US dollars on Coinbase"),
}


# ---------------------------------------------------------------- calendars
def expected_closes(calendar: str) -> pd.Series:
    """Every session that should exist, with the UTC instant it closed.

    The exchange calendar knows holidays, half days and daylight saving.
    Crypto never closes: its day runs 00:00 to 24:00 UTC.
    """
    last = pd.Timestamp(END) - pd.Timedelta(days=1)
    if calendar == "24/7":
        days = pd.date_range(START, last, freq="D")
        return pd.Series((days + pd.Timedelta(days=1)).tz_localize("UTC"), index=days)
    closes = xcals.get_calendar(calendar, start=START, end=last).closes
    closes.index = pd.DatetimeIndex(closes.index).tz_localize(None)
    return closes


def session_index(days, calendar: str) -> pd.DatetimeIndex:
    """Turn session dates into the UTC instant each session closed."""
    days = pd.DatetimeIndex(days)
    closes = expected_closes(calendar).reindex(days)
    if closes.isna().any():
        # a row on a day the market was shut: use the normal close; clean() flags it
        cal = xcals.get_calendar(calendar)
        normal = pd.Timedelta(hours=cal.close_times[-1][1].hour,
                              minutes=cal.close_times[-1][1].minute)
        fallback = (days + normal).tz_localize(cal.tz).tz_convert("UTC")
        closes = closes.fillna(pd.Series(fallback, index=days))
    return pd.DatetimeIndex(closes, name="close_utc")


# ---------------------------------------------------------------- 1. ingest
def download_yfinance(symbol: str) -> pd.DataFrame:
    """Traded prices plus Adj Close and dividends. Not pre-adjusted."""
    df = yf.download(symbol, start=START, end=END, auto_adjust=False, actions=True,
                     multi_level_index=False, progress=False)
    if df is None or df.empty:
        raise SystemExit(f"{symbol}: yfinance returned nothing. Wait a bit and rerun.")
    df.index.name = "Date"
    return df


def download_coinbase(symbol: str) -> pd.DataFrame:
    """Daily candles straight from the exchange, at most 300 per request."""
    rows, day = [], pd.Timestamp(START)
    last = pd.Timestamp(END) - pd.Timedelta(days=1)
    while day <= last:
        stop = min(day + pd.Timedelta(days=290), last)
        url = (f"https://api.exchange.coinbase.com/products/{symbol}/candles"
               f"?granularity=86400&start={day:%Y-%m-%dT00:00:00Z}"
               f"&end={stop:%Y-%m-%dT00:00:00Z}")
        request = urllib.request.Request(url, headers={"User-Agent": "jsf-mentorship"})
        with urllib.request.urlopen(request, timeout=30) as reply:
            rows += json.load(reply)
        day = stop + pd.Timedelta(days=1)
        time.sleep(0.35)
    if not rows:
        raise SystemExit(f"{symbol}: Coinbase returned nothing.")
    df = pd.DataFrame(rows, columns=["Date", "Low", "High", "Open", "Close", "Volume"])
    df["Date"] = pd.to_datetime(df["Date"], unit="s")
    df = df.drop_duplicates().set_index("Date").sort_index()
    return df.loc[START:last, ["Open", "High", "Low", "Close", "Volume"]]


DOWNLOAD = {"yfinance": download_yfinance, "coinbase": download_coinbase}
ENDPOINT = {
    "yfinance": "yfinance.download, auto_adjust=False, actions=True",
    "coinbase": "GET api.exchange.coinbase.com/products/<symbol>/candles, granularity=86400",
}


def snapshot_path(name: str) -> Path:
    return RAW / f"{name}_{UNIVERSE[name][0]}_daily.csv"


def ingest(name: str) -> pd.DataFrame:
    """Download once and save raw. Every later run reads the saved copy."""
    source, symbol, calendar, entity = UNIVERSE[name]
    snap = snapshot_path(name)
    if not snap.exists():
        print(f"downloading {name} from {source}")
        DOWNLOAD[source](symbol).to_csv(snap)
        snap.with_suffix(".provenance.txt").write_text(
            f"source: {source}\n"
            f"endpoint: {ENDPOINT[source]}\n"
            f"symbol: {symbol}\n"
            f"requested_span: {START} to {END} (end not included)\n"
            f"retrieved_utc: {datetime.now(timezone.utc).isoformat()}\n"
            f"calendar: {calendar}, bars stamped at the session close in UTC\n"
            f"entity_believed: {entity}\n",
            encoding="utf-8",
        )
    return prepare(pd.read_csv(snap, index_col=0, parse_dates=True), calendar)


def prepare(raw: pd.DataFrame, calendar: str) -> pd.DataFrame:
    """Add adjusted prices and stamp each row at its UTC close.

    Open, High, Low, Close come out adjusted for dividends: use them for returns.
    traded_close is the price people actually saw that day.
    """
    df = raw.copy()
    df["traded_close"] = df["Close"]
    df["adj_factor"] = df["Adj Close"] / df["Close"] if "Adj Close" in df else 1.0
    for col in ("Open", "High", "Low", "Close"):
        df[col] = df[col] * df["adj_factor"]
    if "Dividends" not in df:
        df["Dividends"] = 0.0
    df["session"] = pd.DatetimeIndex(df.index).normalize()
    df.index = session_index(df["session"], calendar)
    return df[["session", "Open", "High", "Low", "Close", "Volume",
               "traded_close", "adj_factor", "Dividends"]]


# ---------------------------------------------------------------- 2. validate
def validate(df: pd.DataFrame, log: list, calendar: str) -> pd.DataFrame:
    """Broken structure stops the run. Calendar gaps are logged and classified."""
    required = {"session", "Open", "High", "Low", "Close", "Volume"}
    missing = required - set(df.columns)
    assert not missing, f"schema failure: missing {missing}"
    assert len(df) > 0, "schema failure: no rows"

    empty = df["Close"].isna()
    if empty.any():
        days = ", ".join(str(d.date()) for d in df.loc[empty, "session"])
        log.append(f"validate: {int(empty.sum())} rows had no price, treated as missing: {days}")
        df = df[~empty]

    assert (df["Close"] > 0).all(), "range failure: zero or negative close"
    assert df.index.is_monotonic_increasing, "index not sorted"
    dupes = int(df.index.duplicated().sum())
    assert dupes == 0, f"{dupes} duplicate timestamps"

    expected = expected_closes(calendar).index
    have = pd.DatetimeIndex(df["session"])
    unexplained = expected.difference(have)
    weekdays = pd.bdate_range(START, pd.Timestamp(END) - pd.Timedelta(days=1))
    holidays = 0 if calendar == "24/7" else len(weekdays.difference(expected))
    log.append(f"validate: {len(df)} rows, {len(expected)} sessions expected, "
               f"{holidays} weekday holidays, {len(unexplained)} unexplained gaps")
    for day in unexplained:
        log.append(f"validate: UNEXPLAINED GAP {day.date()} (left as a gap)")
    log.append("validate: schema, range, order and duplicate checks passed")
    return df


# ---------------------------------------------------------------- 3. clean
FLAGS = ["flag_outlier", "flag_stale", "flag_volume", "flag_range", "flag_nonsession"]


def load_decisions(path: Path = DECISIONS) -> pd.DataFrame:
    """Your written rulings on flagged rows. The notes at the top of the file say how."""
    cols = ["name", "session", "action", "value", "reason"]
    if not path.exists():
        return pd.DataFrame(columns=cols)
    out = pd.read_csv(path, comment="#")
    assert list(out.columns) == cols, f"{path.name}: columns must be {cols}"
    out["session"] = pd.to_datetime(out["session"], format="%Y-%m-%d")
    return out


def detect(df: pd.DataFrame, log: list, calendar: str) -> pd.DataFrame:
    """Flag anything suspicious. Changes no prices."""
    out = df.copy()
    ret = out["Close"].pct_change()
    med = ret.median()
    mad = (ret - med).abs().median()
    z = (ret - med) / (1.4826 * mad)
    out["flag_outlier"] = z.abs() > Z_THRESHOLD
    for ts in out.index[out["flag_outlier"]]:
        log.append(f"detect: outlier {out.at[ts, 'session'].date()} "
                   f"return={ret[ts]:+.2%} z={z[ts]:.1f}")

    block = (out["traded_close"] != out["traded_close"].shift()).cumsum()
    size = block.groupby(block).transform("size")
    out["flag_stale"] = size >= STALE_RUN
    for _, run in out[out["flag_stale"]].groupby(block):
        log.append(f"detect: stale run {run['session'].iloc[0].date()} to "
                   f"{run['session'].iloc[-1].date()} ({len(run)} equal closes)")

    typical = out["Volume"].rolling(20, min_periods=5).median()
    out["flag_volume"] = (~(out["Volume"] > 0)) | (out["Volume"] > VOLUME_MULT * typical)
    for ts in out.index[out["flag_volume"]]:
        log.append(f"detect: volume {out.at[ts, 'session'].date()} = {out.at[ts, 'Volume']:,.0f}")

    tol = 1e-4  # ignore tiny rounding differences
    top, bottom = out[["Open", "Close"]].max(axis=1), out[["Open", "Close"]].min(axis=1)
    out["flag_range"] = (top > out["High"] * (1 + tol)) | (bottom < out["Low"] * (1 - tol))
    for ts in out.index[out["flag_range"]]:
        log.append(f"detect: open or close outside high-low {out.at[ts, 'session'].date()}")

    out["flag_nonsession"] = ~out["session"].isin(expected_closes(calendar).index)
    for ts in out.index[out["flag_nonsession"]]:
        log.append(f"detect: row on a day the market was shut {out.at[ts, 'session'].date()}")
    return out


def repair(df: pd.DataFrame, log: list, name: str, decisions: pd.DataFrame) -> pd.DataFrame:
    """Two repair rules, both logged and marked in a flag column.

    Rule 1, automatic: zero or missing volume becomes blank, meaning untrusted.
    Rule 2, only from journal/repair_decisions.csv, written by you:
        real     you checked, the row is genuine, leave it alone
        correct  replace the close with the verified traded price in 'value'
    Big moves are never fixed automatically, because some of them are real.
    """
    out = df.copy()
    out["Volume"] = out["Volume"].astype(float)
    out["flag_repaired"] = False
    out["resolution"] = ""

    dead = ~(out["Volume"] > 0)
    for ts in out.index[dead]:
        log.append(f"repair: {out.at[ts, 'session'].date()} volume {out.at[ts, 'Volume']:,.0f} "
                   "set to blank (rule 1: a zero-volume session is untrusted)")
    out.loc[dead, "Volume"] = np.nan
    out.loc[dead, "flag_repaired"] = True

    for row in decisions[decisions["name"] == name].itertuples():
        hit = out.index[out["session"] == row.session]
        assert len(hit) == 1, f"decision for {name} {row.session.date()}: no such row"
        assert row.action in ("real", "correct"), f"unknown action {row.action!r}"
        assert isinstance(row.reason, str) and row.reason.strip(), \
            f"decision for {name} {row.session.date()} needs a reason"
        ts = hit[0]
        if row.action == "correct":
            value = float(row.value)
            assert value > 0, f"decision for {name} {row.session.date()} needs a price"
            old = out.at[ts, "traded_close"]
            out.at[ts, "traded_close"] = value
            out.at[ts, "Close"] = value * out.at[ts, "adj_factor"]
            out.at[ts, "flag_repaired"] = True
            log.append(f"repair: {row.session.date()} close {old:.4f} -> {value:.4f} "
                       f"(rule 2: {row.reason})")
        else:
            log.append(f"resolve: {row.session.date()} verified real, unchanged ({row.reason})")
        out.at[ts, "resolution"] = f"{row.action}: {row.reason}"

    only_volume = dead & ~out[[f for f in FLAGS if f != "flag_volume"]].any(axis=1)
    out.loc[only_volume & (out["resolution"] == ""), "resolution"] = "volume marked untrusted"
    return out


def unresolved(df: pd.DataFrame) -> pd.DataFrame:
    """Flagged rows nobody has ruled on yet."""
    return df[df[FLAGS].any(axis=1) & (df["resolution"] == "")]


def clean(df, log, name, calendar, decisions) -> pd.DataFrame:
    return repair(detect(df, log, calendar), log, name, decisions)


# ---------------------------------------------------------------- 4. align
def align(frames: dict, log: list, clock: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Put every instrument on the New York close clock.

    Rule: union with flagged fills. At each New York close, every instrument
    shows its latest close at or before that instant, never a later one.
      <name>_close   the price
      <name>_age_h   how many hours old that price is
      <name>_filled  True if that market has not closed since the last row
    all_fresh is True when nothing on the row was carried forward.
    Joins use UTC close instants, never dates.
    """
    if clock is None:
        clock = pd.DatetimeIndex(expected_closes(CLOCK))
    clock = clock.as_unit("ns")
    panel = pd.DataFrame(index=clock.rename("clock_utc"))
    for name, df in frames.items():
        src = df[~df["flag_nonsession"]]
        times = src.index.as_unit("ns")
        pos = times.searchsorted(clock, side="right") - 1   # last close <= clock
        ok = pos >= 0
        close = np.where(ok, src["Close"].to_numpy()[pos.clip(0)], np.nan)
        stamp = pd.Series(times[pos.clip(0)], index=panel.index).where(ok)
        panel[f"{name}_close"] = close
        panel[f"{name}_age_h"] = (panel.index.to_series() - stamp).dt.total_seconds() / 3600
        panel[f"{name}_filled"] = (stamp == stamp.shift()) | ~ok
        log.append(f"align: {name} {int(panel[f'{name}_filled'].sum())} filled rows, "
                   f"typical age {panel[f'{name}_age_h'].median():.1f} hours")
    panel["all_fresh"] = ~panel[[f"{n}_filled" for n in frames]].any(axis=1)
    log.append(f"align: {len(panel)} rows, {int(panel['all_fresh'].sum())} with nothing filled")
    log.append("align: WARNING markets with different ages closed at different times. "
               "Do not test whether one leads another on this panel.")
    return panel


# ---------------------------------------------------------------- 5. store
def commit_hash() -> str:
    """Which version of the code made this report."""
    try:
        res = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, cwd=ROOT)
    except OSError:
        return "git not found"
    return res.stdout.strip() or "uncommitted"


def write_report(frames: dict, logs: dict, align_log: list, stamp: datetime) -> Path:
    """The cleaning report, in the layout Section 7.5 asks for."""
    lines = ["CLEANING REPORT", f"dataset: {', '.join(frames)} daily, {START} to {END}",
             f"run_utc: {stamp.isoformat(timespec='seconds')}", f"commit: {commit_hash()}"]
    blocks = [("VALIDATION", ("validate:",)), ("DETECTION", ("detect:", "resolve:")),
              ("REPAIR", ("repair:",))]
    for title, prefixes in blocks:
        lines += ["", title]
        for name, log in logs.items():
            hits = [x for x in log if x.startswith(prefixes)]
            lines += [f"  [{name}] {x}" for x in hits] or [f"  [{name}] nothing to report"]
    lines += ["", "ALIGN"] + [f"  {x}" for x in align_log]

    todo = {n: unresolved(df) for n, df in frames.items()}
    n_todo = sum(len(t) for t in todo.values())
    lines += ["", "JUDGMENT (you complete this, one sentence each)",
              f"  {n_todo} flagged rows still need a ruling in journal/repair_decisions.csv"]
    for name, rows in todo.items():
        for _, r in rows.iterrows():
            kinds = ", ".join(f[5:] for f in FLAGS if r[f])
            lines.append(f"  [{name}] {r['session'].date()} {kinds}: UNRESOLVED")
    total = sum(len(df) for df in frames.values())
    altered = sum(int(df["flag_repaired"].sum()) for df in frames.values())
    lines += ["", "FOOTER", f"  {total} rows, {altered} altered ({altered / total:.3%}), "
              f"{n_todo} unresolved", "  audited by: ____________________   date: ____________"]
    path = REPORTS / f"universe_{stamp:%Y%m%d_%H%M%S}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    for folder in (RAW, PROC, REPORTS):
        folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc)
    decisions = load_decisions()
    unknown = set(decisions["name"]) - set(UNIVERSE)
    assert not unknown, f"repair_decisions.csv has unknown names: {unknown}"

    frames, logs = {}, {}
    for name, (_, _, calendar, _) in UNIVERSE.items():
        log = []
        df = validate(ingest(name), log, calendar)
        frames[name], logs[name] = clean(df, log, name, calendar, decisions), log
    align_log = []
    panel = align(frames, align_log)

    # nothing is written to processed until every instrument has passed
    for name, df in frames.items():
        df.to_parquet(PROC / f"{name}_daily.parquet")
    panel.to_parquet(PROC / "panel_ny_close.parquet")
    report = write_report(frames, logs, align_log, stamp)
    for name, df in frames.items():
        print(f"stored {name}: {len(df)} rows, {len(unresolved(df))} flags to rule on")
    print(f"stored panel: {len(panel)} rows\nreport: {report.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
