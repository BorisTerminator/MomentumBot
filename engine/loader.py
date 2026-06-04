from dataclasses import dataclass, field

import pandas as pd

from engine.state import Bar

ONE_MIN_MS = 60_000
FIVE_MIN_MS = 300_000


@dataclass
class GapReport:
    gaps: list = field(default_factory=list)        # [(prev_open_time, next_open_time)]
    duplicates: list = field(default_factory=list)  # [open_time]
    non_monotonic: list = field(default_factory=list)


def load_1m(path: str) -> list[Bar]:
    df = pd.read_csv(path)
    df["Open time"] = df["Open time"].astype("int64")
    if "Close Time" not in df.columns:
        df["Close Time"] = df["Open time"] + ONE_MIN_MS - 1
    bars = [
        Bar(open_time=int(r["Open time"]), open=float(r["Open"]),
            high=float(r["High"]), low=float(r["Low"]), close=float(r["Close"]),
            volume=float(r["Volume"]), close_time=int(r["Close Time"]))
        for _, r in df.iterrows()
    ]
    return bars


def validate_1m(bars: list[Bar]) -> GapReport:
    report = GapReport()
    seen = set()
    for i, b in enumerate(bars):
        if b.open_time in seen:
            report.duplicates.append(b.open_time)
        seen.add(b.open_time)
        if i == 0:
            continue
        prev = bars[i - 1].open_time
        diff = b.open_time - prev
        if diff < 0:
            report.non_monotonic.append(b.open_time)
        elif diff > ONE_MIN_MS:
            report.gaps.append((prev, b.open_time))
    return report


def cross_check_5m(bars_1m: list[Bar], path_5m: str, tol: float = 1e-9) -> list:
    """Сверяет загруженный 5m-файл с агрегацией 1m. Возвращает список расхождений."""
    df = pd.read_csv(path_5m)
    df["Open time"] = df["Open time"].astype("int64")
    buckets: dict[int, list[Bar]] = {}
    for b in bars_1m:
        key = b.open_time - (b.open_time % FIVE_MIN_MS)
        buckets.setdefault(key, []).append(b)

    mismatches = []
    for _, r in df.iterrows():
        key = int(r["Open time"])
        group = buckets.get(key)
        if not group:
            mismatches.append((key, "no_1m_bars"))
            continue
        agg_open = group[0].open
        agg_close = group[-1].close
        agg_high = max(g.high for g in group)
        agg_low = min(g.low for g in group)
        agg_vol = sum(g.volume for g in group)
        if (abs(agg_open - float(r["Open"])) > tol
                or abs(agg_close - float(r["Close"])) > tol
                or abs(agg_high - float(r["High"])) > tol
                or abs(agg_low - float(r["Low"])) > tol
                or abs(agg_vol - float(r["Volume"])) > tol):
            mismatches.append((key, "ohlcv_mismatch"))
    return mismatches
