"""
src/audit.py  (Module 3)
The twelve-point data audit (Section 9), one report for the whole universe.

Run after pipeline.py:   uv run python src/audit.py

PASS means the script checked it. YOU means a person has to look, and the
report leaves a line for your answer. It never passes a point it cannot check.

Point 5 needs a second source. Crypto is compared with Kraken automatically.
For each fund, save a price history from another site as
    data/raw/crosscheck_SPY.csv    (one per name)
with a Date column (YYYY-MM-DD or US month/day/year) and a Close column.
"""

import json
import urllib.request
from datetime import datetime, timezone

import pandas as pd

from pipeline import (END, FLAGS, PROC, RAW, ROOT, START, UNIVERSE, commit_hash,
                      expected_closes, snapshot_path, unresolved)

OUT = ROOT / "results" / "audit"
KRAKEN = {"BTC": "XBTUSD", "ETH": "ETHUSD"}


def second_source(name: str) -> pd.Series | None:
    """Closes from an independent source, indexed by session date."""
    path = RAW / f"crosscheck_{name}.csv"
    if not path.exists() and name in KRAKEN:
        url = f"https://api.kraken.com/0/public/OHLC?pair={KRAKEN[name]}&interval=1440"
        try:
            with urllib.request.urlopen(url, timeout=30) as reply:
                result = json.load(reply)["result"]
        except (OSError, KeyError, ValueError) as err:
            print(f"{name}: Kraken check failed ({err})")
            return None
        rows = next(v for k, v in result.items() if k != "last")
        pd.DataFrame({"Date": pd.to_datetime([r[0] for r in rows], unit="s"),
                      "Close": [r[4] for r in rows]}).to_csv(path, index=False)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    col = "Close" if "Close" in df else "Close/Last"
    close = df[col].astype(str).str.replace(r"[$,]", "", regex=True).astype(float)
    return pd.Series(close.to_numpy(), index=pd.to_datetime(df["Date"])).sort_index()


def dividend_seam(df: pd.DataFrame) -> str | None:
    """Recompute the latest dividend factor by hand and compare with the vendor."""
    days = df.index[df["Dividends"] > 0]
    if len(days) == 0:
        return None
    i = df.index.get_loc(days[-1])
    if i == 0:
        return None
    prior, ex = df.iloc[i - 1], df.iloc[i]
    ours = (prior["traded_close"] - ex["Dividends"]) / prior["traded_close"]
    vendor = prior["adj_factor"] / ex["adj_factor"]
    gap = (vendor / ours - 1) * 1e4
    return (f"{ex['session'].date()} dividend {ex['Dividends']:.4f}, prior close "
            f"{prior['traded_close']:.4f}: factor by hand {ours:.6f}, vendor {vendor:.6f}, "
            f"gap {gap:+.2f} bp {'PASS' if abs(gap) < 1 else 'YOU: does not reconcile'}")


def main() -> None:
    frames = {n: pd.read_parquet(PROC / f"{n}_daily.parquet") for n in UNIVERSE}
    points = []

    def point(title, results, human=None):
        points.append((title, results, human))

    point("Provenance", {n: "PASS" if snapshot_path(n).with_suffix(".provenance.txt").exists()
                         else "FAIL: no provenance file" for n in frames},
          "Is each ticker the entity you think it is for the whole span? (Section 2.3)")

    rows, gaps = {}, {}
    for n, df in frames.items():
        want = expected_closes(UNIVERSE[n][2]).index
        have = pd.DatetimeIndex(df.loc[~df["flag_nonsession"], "session"])
        lost = want.difference(have)
        rows[n] = f"{len(have)} of {len(want)} sessions " + ("PASS" if len(lost) == 0 else "see point 3")
        gaps[n] = "PASS, no unexplained gaps" if len(lost) == 0 else \
            f"YOU: explain {len(lost)}: " + ", ".join(str(d.date()) for d in lost[:20]) + \
            (" ..." if len(lost) > 20 else "")
    point("Completeness", rows)
    point("Calendar integrity", gaps, "For each gap: halt, vendor hole, or something else?")

    point("Adjustment verification",
          {n: dividend_seam(df) or "no dividends, nothing to adjust" for n, df in frames.items()},
          "Redo one of these on paper and write your numbers here.")

    diffs = {}
    for n, df in frames.items():
        other = second_source(n)
        if other is None:
            diffs[n] = f"YOU: no second source. Save data/raw/crosscheck_{n}.csv and rerun"
            continue
        ours = df.set_index("session")["traded_close"]
        both = ours.index.intersection(other.index)
        if len(both) < 10:
            diffs[n] = f"YOU: only {len(both)} dates overlap, need 10"
            continue
        pick = both[[round(i * (len(both) - 1) / 9) for i in range(10)]]
        bp = (ours[pick] / other[pick] - 1) * 1e4
        diffs[n] = f"10 rows, largest difference {bp.abs().max():.1f} bp on {bp.abs().idxmax().date()} " + \
            ("PASS" if bp.abs().max() < 1 else "YOU: say why")
    point("Cross-source spot check", diffs,
          "Name the cause of each difference: adjustment, rounding, or a different venue.")

    point("Timestamp audit", {n: "closes seen (UTC): " + ", ".join(
        f"{t} x{c}" for t, c in df.index.strftime("%H:%M").value_counts().items())
        for n, df in frames.items()},
        "Funds should show two main times, summer and winter, plus a few half days. Crypto only 00:00.")

    def flagged(flag, what):
        res = {}
        for n, df in frames.items():
            hit, todo = df[df[flag]], unresolved(df)
            left = todo[todo[flag]]
            res[n] = f"{len(hit)} {what}, " + ("PASS" if len(left) == 0 else
                     f"YOU: {len(left)} UNRESOLVED " + ", ".join(str(d.date()) for d in left["session"][:12])
                     + (" ..." if len(left) > 12 else ""))
        return res

    point("Outlier scan", flagged("flag_outlier", "flagged"),
          "Rule on each in journal/repair_decisions.csv, then rerun pipeline.py and audit.py.")
    point("Staleness", flagged("flag_stale", "rows in stale runs"))
    point("Volume sanity", flagged("flag_volume", "flagged"),
          "Coinbase volume is one venue's slice of the market, not the total.")
    point("Revision exposure", {n: "prices do not revise, but dividend factors do; the snapshot "
                                   "date is the version" if n not in KRAKEN else "not revised"
                                for n in frames})
    point("Universe construction",
          {"all": "YOU: these names were picked by hand today, knowing they survived"},
          "Write in the journal what that does to any result built on this universe.")
    point("Documentation", {"all": "PASS, this file"})

    stamp = datetime.now(timezone.utc)
    lines = ["# Twelve-point data audit", "",
             f"- Universe: {', '.join(frames)}, {START} to {END} (end not included)",
             f"- Run (UTC): {stamp.isoformat(timespec='seconds')}", f"- Commit: {commit_hash()}", ""]
    for i, (title, results, human) in enumerate(points, 1):
        lines += [f"## {i}. {title}"] + [f"- {n}: {r}" for n, r in results.items()]
        if human:
            lines += [f"- Question for you: {human}", "- Your answer: "]
        lines.append("")
    other = {n: int(df[["flag_range", "flag_nonsession"]].any(axis=1).sum()) for n, df in frames.items()}
    lines += ["## Other flags", f"- Outside high-low, or on a shut day: {other}", "",
              "Audited by: ____________________  Date: ____________", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"audit_{stamp:%Y%m%d_%H%M%S}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    todo = sum(str(r).count("YOU") for _, res, _ in points for r in res.values())
    print(f"audit: {path.relative_to(ROOT)}\n{todo} results need you, "
          f"plus the 'Your answer' lines")


if __name__ == "__main__":
    main()
