"""
src/test_pipeline.py  (Module 3)
Tiny made-up datasets, each with one known defect. The pipeline must catch each.

Run before any real data run:   uv run python src/test_pipeline.py
"""

import numpy as np
import pandas as pd

from pipeline import (align, clean, detect, expected_closes, load_decisions, prepare,
                      repair, session_index, unresolved, validate)

NONE = pd.DataFrame(columns=["name", "session", "action", "value", "reason"])


def frame(closes, volume=None, calendar="XNYS", start="2025-01-06", dividends=None):
    """A small price table on real sessions of the given calendar."""
    n = len(closes)
    days = expected_closes(calendar)[start:].index[:n]
    c = np.array(closes, dtype=float)
    raw = pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c,
                        "Volume": [1_000_000] * n if volume is None else volume}, index=days)
    if dividends is not None:
        raw["Dividends"] = dividends
    return prepare(raw, calendar)


def ok(label):
    print(f"ok    {label}")


def must_stop(fn, label):
    try:
        fn()
    except AssertionError:
        return ok(f"stops on {label}")
    raise SystemExit(f"FAIL  {label}: defect not caught")


def ruling(**kw):
    row = {"name": "T", "session": None, "action": "real", "value": np.nan, "reason": "checked"}
    row.update(kw)
    row["session"] = pd.Timestamp(row["session"])
    return pd.DataFrame([row])


# ---- defects that must stop the run
must_stop(lambda: validate(frame([100, 101, -5, 102]), [], "XNYS"), "negative close")
must_stop(lambda: validate(frame([100, 101]).drop(columns="Volume"), [], "XNYS"), "missing column")
must_stop(lambda: validate(frame([100, 101]).iloc[:0], [], "XNYS"), "empty data")
good = frame([100, 101, 102, 103])
must_stop(lambda: validate(good.iloc[::-1], [], "XNYS"), "unsorted dates")
must_stop(lambda: validate(pd.concat([good, good.iloc[[1]]]).sort_index(), [], "XNYS"),
          "duplicate timestamp")

# ---- gaps: holidays are explained, real holes are listed by date
full = frame([100 + i * 0.01 for i in range(len(expected_closes("XNYS")))], start="2018")
log = []
validate(full, log, "XNYS")
assert " 0 unexplained gaps" in log[0], log[0]
ok("holidays are not reported as gaps")
log = []
validate(full.drop(full.index[[50, 90]]), log, "XNYS")
assert " 2 unexplained gaps" in log[0] and sum("UNEXPLAINED GAP" in x for x in log) == 2
ok("two missing sessions found and listed")
blank = full.copy()
blank.iloc[70, blank.columns.get_loc("Close")] = np.nan
log = []
assert len(validate(blank, log, "XNYS")) == len(full) - 1 and "had no price" in log[0]
ok("row with no price treated as missing and logged")

# ---- defects that must be flagged with the price left alone
wiggle = [100, 100.5, 100.2, 100.9, 101.2, 100.7, 101.0, 100.4]
spike = frame(wiggle[:2] + [180] + wiggle[3:])
out = clean(spike, [], "T", "XNYS", NONE)
assert out["flag_outlier"].any() and (out["Close"] == spike["Close"]).all()
assert not out["flag_repaired"].any() and len(unresolved(out)) >= 1
ok("spike flagged, not altered, listed as unresolved")
out = detect(frame([100, 100.5, 101, 101, 101, 101, 101.5, 102]), [], "XNYS")
assert out["flag_stale"].sum() == 4
ok("stale run flagged")
paid = frame([100, 100, 100, 100.5, 101], dividends=[0, 0, 0, 0, 0])
paid["Close"] *= [0.98, 0.99, 1.0, 1.0, 1.0]
assert detect(paid, [], "XNYS")["flag_stale"].sum() == 3
ok("stale run found on traded price even when adjusted price moves")
vol = [1_000_000] * 8
vol[6] = 50_000_000
out = clean(frame(wiggle, volume=vol), [], "T", "XNYS", NONE)
assert out["flag_volume"].sum() == 1 and out["Volume"].iloc[6] == 50_000_000
ok("huge volume flagged, not altered")
bad = frame(wiggle)
bad.iloc[3, bad.columns.get_loc("High")] = 90
assert detect(bad, [], "XNYS")["flag_range"].sum() == 1
ok("close above the day's high flagged")
raw = pd.DataFrame({c: [100.0, 101.0, 102.0] for c in ("Open", "High", "Low", "Close")}
                   | {"Volume": [1, 1, 1]}, index=pd.to_datetime(["2025-07-03", "2025-07-04", "2025-07-07"]))
assert detect(prepare(raw, "XNYS"), [], "XNYS")["flag_nonsession"].tolist() == [False, True, False]
ok("row on a market holiday flagged")

# ---- repairs: always logged, always flagged
vol = [1_000_000] * 8
vol[5] = 0
log = []
out = clean(frame(wiggle, volume=vol), log, "T", "XNYS", NONE)
assert np.isnan(out["Volume"].iloc[5]) and out["flag_repaired"].sum() == 1
assert sum(x.startswith("repair:") for x in log) == 1 and len(unresolved(out)) == 0
ok("zero volume blanked, flagged and logged")
day = spike["session"].iloc[2]
log = []
out = clean(spike, log, "T", "XNYS", ruling(session=day, action="correct", value=100.2))
assert out["Close"].iloc[2] == 100.2 and out["flag_repaired"].sum() == 1
assert sum("180.0000 -> 100.2000" in x for x in log) == 1
ok("verified correction applied, flagged and logged")
out = clean(spike, [], "T", "XNYS", ruling(session=day))
assert (out["Close"] == spike["Close"]).all() and not out["flag_repaired"].any()
ok("move ruled real is left alone")
must_stop(lambda: repair(detect(spike, [], "XNYS"), [], "T", ruling(session="2025-01-01")),
          "a ruling on a date that is not in the data")
must_stop(lambda: repair(detect(spike, [], "XNYS"), [], "T", ruling(session=day, reason=" ")),
          "a ruling with no reason")

# ---- adjusted prices (Example 3.1: 0.50 dividend, prior close 40)
raw = pd.DataFrame({c: [40.0, 40.10] for c in ("Open", "High", "Low", "Close")}
                   | {"Adj Close": [39.50, 40.10], "Volume": [1, 1]},
                   index=pd.to_datetime(["2025-01-06", "2025-01-07"]))
adj = prepare(raw, "XNYS")
assert abs(adj["Close"].pct_change().iloc[1] - (40.10 / 39.50 - 1)) < 1e-12
assert adj["traded_close"].tolist() == [40.0, 40.10]
ok("dividend adjustment right, traded price kept")

# ---- closing times
hour = lambda d, cal: session_index([pd.Timestamp(d)], cal)[0].strftime("%d %H:%M")
assert hour("2025-01-06", "XNYS") == "06 21:00" and hour("2025-07-07", "XNYS") == "07 20:00"
ok("New York close is 21:00 UTC in winter, 20:00 in summer")
assert hour("2024-11-29", "XNYS") == "29 18:00"
ok("half day closes early")
assert hour("2025-01-06", "XASX") == "06 05:00" and hour("2025-07-07", "XASX") == "07 06:00"
assert hour("2025-01-06", "24/7") == "07 00:00"
ok("Sydney and crypto closes right")

# ---- align must never show a price before it existed
us = clean(frame([100, 101, 102, 103, 104]), [], "US", "XNYS", NONE)
au = clean(frame([10, 11, 12, 13, 14, 15], calendar="XASX"), [], "AU", "XASX", NONE)
btc = clean(frame([1, 2, 3, 4, 5], calendar="24/7"), [], "BTC", "24/7", NONE)
panel = align({"US": us, "AU": au, "BTC": btc}, [], clock=us.index)
assert panel["US_close"].tolist() == [100, 101, 102, 103, 104] and (panel["US_age_h"] == 0).all()
assert (panel[[c for c in panel if c.endswith("_age_h")]].min() >= 0).all()
assert np.isnan(panel["BTC_close"].iloc[0]) and panel["BTC_close"].iloc[1] == 1
ok("align never uses a price from the future")
panel = align({"US": us, "AU": au.drop(au.index[2])}, [], clock=us.index)
assert panel["AU_filled"].tolist() == [False, False, True, False, False]
assert panel["AU_close"].iloc[2] == 11 and not panel["all_fresh"].iloc[2]
ok("carried-forward price is flagged")

# ---- the decisions file must be readable as shipped
load_decisions()
ok("repair_decisions.csv loads")

# ---- clean data must pass untouched
rng = np.random.default_rng(1)
healthy = frame(100 * np.cumprod(1 + rng.normal(0, 0.01, 60)))
out = clean(validate(healthy, [], "XNYS"), [], "T", "XNYS", NONE)
assert len(unresolved(out)) == 0 and not out["flag_repaired"].any()
assert (out["Close"] == healthy["Close"]).all()
ok("healthy data passes untouched")
print("all pipeline tests passed")
