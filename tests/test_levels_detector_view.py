"""Спек №2.1: детектор отдаёт LevelView (реестр + канал), гейт после слома,
сломанная граница уходит в реестр, no-lookahead на LevelView."""
from engine.state import Bar, MarketState
from engine.levels.config import LevelConfig
from engine.levels.types import LevelView
from engine.levels.detector import LevelDetector


def _bar(i, hi, lo, c=None, v=1.0):
    t = i * 300_000
    c = (hi + lo) / 2 if c is None else c
    return Bar(open_time=t, open=c, high=hi, low=lo, close=c, volume=v,
               close_time=t + 299_999)


def _state(bar):
    return MarketState(now=bar.close_time, price=bar.close, closed_5m=[bar],
                       forming_5m=None, new_5m_closed=True, positions=[],
                       equity=0.0, cash=0.0, open_orders=[], fills=[])


def _feed(det, bars):
    view = None
    for b in bars:
        view = det.update(_state(b))
    return view


RANGE = [(20.0, 18.0, 20.0), (15.0, 13.0, 14.0),
         (12.0, 10.0, 10.0), (15.0, 13.0, 15.0)]


def _range_bars(n_cycles, start=0):
    bars = []
    i = start
    for _ in range(n_cycles):
        for hi, lo, c in RANGE:
            bars.append(_bar(i, hi, lo, c))
            i += 1
    return bars


def _ramp(start_i, base0, step, n, v=5.0):
    """Continuous strong up-trend (no gap): clearly non-consolidating."""
    bars = []
    base = base0
    for k in range(n):
        base += step
        bars.append(_bar(start_i + k, base + 1, base - 1, base, v=v))
    return bars


def _cfg(**kw):
    base = dict(swing_n=1, swing_atr_mult=0.0, min_touches=3, tol_atr_mult=2.0,
                require_containment=False, break_require_volume=False,
                break_confirm_bars=2, cluster_tol_atr_mult=1.0,
                decay_half_life_bars=10_000, prune_strength=0.2,
                consol_bars=4, consol_atr_mult=2.0)
    base.update(kw)
    return LevelConfig(**base)


def test_update_returns_a_levelview():
    det = LevelDetector(_cfg())
    view = _feed(det, _range_bars(4))
    assert isinstance(view, LevelView)
    assert isinstance(view.levels, list)
    assert hasattr(view, "channel")
    assert view.price == 15.0


def test_registry_active_even_without_channel():
    # min_touches very high -> no channel ever, but swings still register
    det = LevelDetector(_cfg(min_touches=99))
    view = _feed(det, _range_bars(4))
    assert view.channel is None
    assert len(view.levels) > 0


def test_channel_stays_none_while_trending_after_break():
    det = LevelDetector(_cfg())
    _feed(det, _range_bars(4))
    assert det.current is not None      # channel formed
    view = _feed(det, _ramp(16, 18.0, 4.0, 8))   # strong continuous up-trend
    assert view.channel is None         # broken and not rebuilt during trend


def test_broken_boundary_is_remembered_in_registry():
    det = LevelDetector(_cfg())
    _feed(det, _range_bars(4))
    broken_price = det.current.resistance.value_at(det.current.created_at)
    view = _feed(det, _ramp(16, 18.0, 4.0, 6))
    nearest = min(abs(lv.price - broken_price) for lv in view.levels)
    assert nearest <= 2.0               # a level sits near the broken boundary


def test_no_lookahead_levelview_prefix_invariance():
    bars = _range_bars(10)

    def sig_at(det_bars, idx):
        det = LevelDetector(_cfg())
        sig = None
        for i, b in enumerate(det_bars):
            v = det.update(_state(b))
            if i == idx:
                prices = tuple(round(lv.price, 6) for lv in v.levels)
                ctype = v.channel.type if v.channel else None
                sig = (prices, ctype)
        return sig

    full = sig_at(bars, 24)
    prefix = sig_at(bars[:25], 24)
    assert full == prefix
