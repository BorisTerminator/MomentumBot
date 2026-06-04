import pandas as pd
from engine.loader import load_1m, validate_1m, cross_check_5m

def _write_csv(path, rows):
    # rows: list of (open_time, o, h, l, c, v)
    df = pd.DataFrame(rows, columns=["Open time", "Open", "High", "Low",
                                     "Close", "Volume"])
    df["Close Time"] = df["Open time"] + 59_999
    df.to_csv(path, index=False)

def test_load_1m_parses_bars(tmp_path):
    p = tmp_path / "m1.csv"
    _write_csv(p, [(0, 0.10, 0.11, 0.09, 0.105, 100.0),
                   (60000, 0.105, 0.106, 0.10, 0.101, 50.0)])
    bars = load_1m(str(p))
    assert len(bars) == 2
    assert bars[0].open_time == 0 and bars[0].close == 0.105
    assert bars[1].close_time == 60000 + 59_999

def test_validate_detects_gap(tmp_path):
    p = tmp_path / "gap.csv"
    _write_csv(p, [(0, 0.1, 0.1, 0.1, 0.1, 1.0),
                   (120000, 0.1, 0.1, 0.1, 0.1, 1.0)])  # пропущена минутка 60000
    bars = load_1m(str(p))
    report = validate_1m(bars)
    assert report.gaps == [(0, 120000)]
    assert report.duplicates == []

def test_validate_detects_duplicate(tmp_path):
    p = tmp_path / "dup.csv"
    _write_csv(p, [(0, 0.1, 0.1, 0.1, 0.1, 1.0),
                   (0, 0.1, 0.1, 0.1, 0.1, 1.0)])
    report = validate_1m(load_1m(str(p)))
    assert report.duplicates == [0]

def test_cross_check_5m_matches_aggregation(tmp_path):
    m1 = tmp_path / "m1.csv"
    rows = [(i * 60000, 0.10, 0.10 + i * 0.001, 0.09, 0.10 + i * 0.0005, 10.0)
            for i in range(5)]
    _write_csv(m1, rows)
    # эталонный 5m: open первой, close последней, high=max, low=min, vol=сумма
    m5 = tmp_path / "m5.csv"
    pd.DataFrame([[0, 0.10, 0.104, 0.09, 0.102, 50.0, 299_999]],
                 columns=["Open time", "Open", "High", "Low", "Close",
                          "Volume", "Close Time"]).to_csv(m5, index=False)
    bars = load_1m(str(m1))
    mismatches = cross_check_5m(bars, str(m5))
    assert mismatches == []

def test_validate_detects_non_monotonic(tmp_path):
    p = tmp_path / "nonmono.csv"
    _write_csv(p, [(120000, 0.1, 0.1, 0.1, 0.1, 1.0),
                   (60000, 0.1, 0.1, 0.1, 0.1, 1.0)])   # время идёт назад
    report = validate_1m(load_1m(str(p)))
    assert report.non_monotonic == [60000]
