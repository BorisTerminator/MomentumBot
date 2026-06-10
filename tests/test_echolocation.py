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


# --- признаки эхолокации --------------------------------------------------

def test_search_mode_corridor_zero():
    fx, bars = _make_fx()
    vec, idx = _step(fx, bars, 100.0, [], [_lv(102.0), _lv(98.0)])
    assert fx.anchor is None
    assert vec[idx["corridor_pos"]] == 0.0


def test_wall_dist_nearest_above_is_positive():
    fx, bars = _make_fx()
    # сверху ближе (101, дист 1) чем снизу (97, дист 3) → знак +
    vec, idx = _step(fx, bars, 100.0, [], [_lv(101.0), _lv(97.0)])
    assert vec[idx["wall_dist"]] > 0


def test_wall_dist_nearest_below_is_negative():
    fx, bars = _make_fx()
    # снизу ближе (99) чем сверху (105) → знак −
    vec, idx = _step(fx, bars, 100.0, [], [_lv(105.0), _lv(99.0)])
    assert vec[idx["wall_dist"]] < 0


def test_corridor_pos_progress_to_wall():
    fx, bars = _make_fx()
    pos = [_pos(100.0, entry_time=0)]
    lv = [_lv(110.0)]                       # стена-цель сверху на +10
    seq = []
    for price in (100.0, 105.0, 110.0, 115.0):
        vec, idx = _step(fx, bars, price, pos, lv)
        seq.append(round(float(vec[idx["corridor_pos"]]), 6))
    assert fx.anchor == 100.0
    assert seq == [0.0, 0.5, 1.0, 1.5]      # 1.5 = clamp Cc (пробой)


def test_corridor_pos_negative_below_anchor():
    fx, bars = _make_fx()
    vec, idx = _step(fx, bars, 95.0, [_pos(100.0, entry_time=0)], [_lv(90.0)])
    assert round(float(vec[idx["corridor_pos"]]), 6) == -0.5


def test_corridor_atr_fallback_no_wall():
    fx, bars = _make_fx()
    # якорь 100, стен сверху нет (только снизу), цена 105; ATR=2, K=5 → 5/(5*2)=0.5
    vec, idx = _step(fx, bars, 105.0, [_pos(100.0, entry_time=0)], [_lv(90.0)])
    assert round(float(vec[idx["corridor_pos"]]), 6) == 0.5


def test_reach_far_wall_up_and_empty():
    fx, bars = _make_fx()
    # дальняя стена сверху = 108 → |1-100/108|=0.074..., /0.15
    vec, idx = _step(fx, bars, 100.0, [], [_lv(102.0), _lv(108.0)])
    assert vec[idx["reach_up"]] > 0
    assert vec[idx["reach_dn"]] == 0.0     # снизу стен нет


def test_echo_near_dominates_far():
    near_fx, bars = _make_fx()
    v_near, idx = _step(near_fx, bars, 100.0, [], [_lv(101.0, strength=1.0)])
    far_fx, _ = _make_fx()
    v_far, _ = _step(far_fx, bars, 100.0, [], [_lv(110.0, strength=1.0)])
    assert v_near[idx["echo_up"]] > v_far[idx["echo_up"]]


def test_no_levels_all_neutral():
    fx, bars = _make_fx()
    vec, idx = _step(fx, bars, 100.0, [], [])
    for name in ("wall_dist", "wall_str", "reach_up", "reach_dn",
                 "echo_up", "echo_dn", "corridor_pos"):
        assert vec[idx[name]] == 0.0


# --- viz debug-оверлей ----------------------------------------------------

def test_debug_overlays_empty_when_flat():
    fx, bars = _make_fx()
    _step(fx, bars, 100.0, [], [_lv(102.0)])
    assert fx.debug_overlays() == []


def test_debug_overlays_anchor_and_target_in_trade():
    fx, bars = _make_fx()
    _step(fx, bars, 105.0, [_pos(100.0, entry_time=0)], [_lv(110.0)])
    ov = fx.debug_overlays()
    kinds = {o["kind"] for o in ov}
    ys = {round(o["y"], 6) for o in ov}
    assert kinds == {"hline"}
    assert 100.0 in ys          # якорь
    assert 110.0 in ys          # стена-цель corridor_pos
    assert any(o["style"] == "anchor" for o in ov)
    assert any(o["style"] == "corridor" for o in ov)
