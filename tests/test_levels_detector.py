from engine.state import Bar, MarketState
from engine.levels.config import LevelConfig
from engine.levels.types import FormationType
from engine.levels.detector import LevelDetector


def _closed_bar(i, hi, lo, c=None, v=1.0):
    t = i * 300_000
    c = (hi + lo) / 2 if c is None else c
    return Bar(open_time=t, open=c, high=hi, low=lo, close=c, volume=v,
               close_time=t + 299_999)


def _state(now, price, new_closed, last_bar):
    # MarketState carrying only what the detector reads
    return MarketState(now=now, price=price, closed_5m=[last_bar],
                       forming_5m=None, new_5m_closed=new_closed,
                       positions=[], equity=0.0, cash=0.0,
                       open_orders=[], fills=[])


def _feed_range(det, n_cycles):
    """Oscillate between support 10 and resistance 20 to plant touches."""
    f = None
    i = 0
    for _ in range(n_cycles):
        for hi, lo, c in [(20.0, 18.0, 20.0), (15.0, 13.0, 14.0),
                          (12.0, 10.0, 10.0), (15.0, 13.0, 15.0)]:
            bar = _closed_bar(i, hi, lo, c)
            f = det.update(_state(bar.close_time, c, True, bar))
            i += 1
    return f


def test_detector_finds_range_then_holds():
    cfg = LevelConfig(swing_n=1, swing_atr_mult=0.0, min_touches=3,
                      tol_atr_mult=2.0, flat_slope_atr=0.2,
                      require_containment=False)
    det = LevelDetector(cfg)
    f = _feed_range(det, n_cycles=4)
    assert f.channel is not None
    assert f.channel.type in (FormationType.RANGE, FormationType.ASCENDING,
                              FormationType.DESCENDING, FormationType.CONTRACTING)


def test_returns_none_when_no_swings():
    cfg = LevelConfig(swing_n=2, swing_atr_mult=0.0, min_touches=3)
    det = LevelDetector(cfg)
    f = None
    for i in range(20):
        bar = _closed_bar(i, 10.0, 10.0, 10.0)   # dead flat, no swings
        f = det.update(_state(bar.close_time, 10.0, True, bar))
    assert f.channel is None
    assert f.levels == []


def test_no_recompute_between_closes():
    cfg = LevelConfig(swing_n=1, swing_atr_mult=0.0, min_touches=3,
                      tol_atr_mult=2.0, require_containment=False)
    det = LevelDetector(cfg)
    before = _feed_range(det, n_cycles=4)
    # a non-close step must return the same cached view, no rebuild
    last = _closed_bar(999, 15.0, 13.0, 15.0)
    same = det.update(_state(last.close_time, 15.0, False, last))
    assert same is before


def test_no_lookahead_prefix_invariance():
    """Formation at bar t must not depend on bars after t."""
    cfg = LevelConfig(swing_n=1, swing_atr_mult=0.0, min_touches=3,
                      tol_atr_mult=2.0, require_containment=False)

    pattern = [(20.0, 18.0, 20.0), (15.0, 13.0, 14.0),
               (12.0, 10.0, 10.0), (15.0, 13.0, 15.0)]
    bars = [_closed_bar(i, *pattern[i % 4]) for i in range(40)]

    # Run A: feed all 40 bars, record formation type at bar index 24.
    detA = LevelDetector(cfg)
    typ_at_24 = None
    for i, b in enumerate(bars):
        f = detA.update(_state(b.close_time, b.close, True, b))
        if i == 24:
            typ_at_24 = f.channel.type if (f and f.channel) else None

    # Run B: feed only the prefix up to bar 24.
    detB = LevelDetector(cfg)
    typ_prefix = None
    for b in bars[:25]:
        f = detB.update(_state(b.close_time, b.close, True, b))
        typ_prefix = f.channel.type if (f and f.channel) else None

    assert typ_at_24 == typ_prefix


def test_levels_demo_emits_overlays_into_recorder():
    from examples.levels_demo import build_demo
    doc = build_demo()
    # at least one frame carries polyline overlays from a formation
    has_polyline = any(o["kind"] == "polyline"
                       for f in doc["frames"] for o in f["overlays"])
    assert has_polyline
    assert len(doc["bars_5m"]) >= 1
