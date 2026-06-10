import numpy as np

from engine.state import Bar, MarketState
from engine.orders import Position, Side
from engine.levels.types import HLevel, LevelView
from engine.features.config import FeatureConfig
from engine.features.extractor import FeatureExtractor

BAR = 300_000


def _bars(n):
    """n закрытых 5m-баров с постоянным диапазоном → ATR>0, моментум≈0."""
    return [Bar(i * BAR, 100.0, 101.0, 99.0, 100.0, 10.0, i * BAR + 299_999)
            for i in range(n)]


def _lv(price, strength=1.0):
    return HLevel(price=price, strength=strength, touches=1, last_touch=0, created_at=0)


def _pos(entry_price, side=Side.BUY, qty=1.0, entry_time=0):
    return Position(id=1, side=side, qty=qty, entry_price=entry_price,
                    entry_time=entry_time)


def _make_fx(cfg=None, n_warm=21):
    """Прогреваем экстрактор n_warm закрытыми барами (без позиций/уровней)."""
    fx = FeatureExtractor(cfg or FeatureConfig())
    bars = _bars(n_warm)
    for i in range(n_warm):
        closed = bars[:i + 1]
        st = MarketState(now=closed[-1].close_time, price=100.0, closed_5m=closed,
                         forming_5m=None, new_5m_closed=True, positions=[],
                         equity=1000.0, cash=0.0, open_orders=[], fills=[])
        fx.update(st, LevelView(levels=[], channel=None, price=100.0))
    return fx, bars


def _step(fx, bars, price, positions, levels, now=None):
    closed = bars[:]
    if now is None:
        now = closed[-1].close_time + 60_000
    st = MarketState(now=now, price=price, closed_5m=closed, forming_5m=None,
                     new_5m_closed=False, positions=positions, equity=1000.0,
                     cash=0.0, open_orders=[], fills=[])
    vec = fx.update(st, LevelView(levels=levels, channel=None, price=price))
    idx = {nm: i for i, nm in enumerate(fx.names)}
    return vec, idx


# --- якорь ---------------------------------------------------------------

def test_anchor_none_when_flat():
    fx, bars = _make_fx()
    _step(fx, bars, price=100.0, positions=[], levels=[])
    assert fx.anchor is None


def test_anchor_latches_first_entry():
    fx, bars = _make_fx()
    _step(fx, bars, price=100.0, positions=[_pos(100.0, entry_time=0)], levels=[])
    assert fx.anchor == 100.0


def test_anchor_frozen_on_pyramid():
    fx, bars = _make_fx()
    _step(fx, bars, 100.0, [_pos(100.0, qty=1.0, entry_time=0)], [])
    # добор в ту же сторону, новая нога позже и по другой цене
    _step(fx, bars, 104.0, [_pos(100.0, qty=1.0, entry_time=0),
                            Position(id=2, side=Side.BUY, qty=1.0,
                                     entry_price=104.0, entry_time=BAR)], [])
    assert fx.anchor == 100.0          # якорь не сдвинулся


def test_anchor_relatches_on_flip():
    fx, bars = _make_fx()
    _step(fx, bars, 100.0, [_pos(100.0, side=Side.BUY, entry_time=0)], [])
    _step(fx, bars, 108.0, [_pos(108.0, side=Side.SELL, entry_time=BAR)], [])
    assert fx.anchor == 108.0


def test_anchor_auto_resets_on_flat():
    fx, bars = _make_fx()
    _step(fx, bars, 100.0, [_pos(100.0, entry_time=0)], [])
    _step(fx, bars, 103.0, [], [])
    assert fx.anchor is None


def test_reset_forces_search_mode():
    fx, bars = _make_fx()
    _step(fx, bars, 100.0, [_pos(100.0, entry_time=0)], [])
    fx.reset()
    assert fx.anchor is None
