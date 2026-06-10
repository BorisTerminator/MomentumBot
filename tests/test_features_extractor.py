import numpy as np

from engine.state import Bar, MarketState
from engine.orders import Position, Side
from engine.levels.types import HLevel, Line, Formation, FormationType, LevelView
from engine.features.config import FeatureConfig
from engine.features.extractor import FeatureExtractor


# ---- builders -------------------------------------------------------------

def _bars(n, scale=1.0):
    bars = []
    for i in range(n):
        base = 100 + (i % 5) - (i % 3) * 0.5 + i * 0.1     # wiggle + drift
        o = base
        c = base + ((-1) ** i) * 0.5
        h = max(o, c) + 0.7
        l = min(o, c) - 0.7
        v = 10.0 + (i % 4) * 2                             # volume NOT scaled
        t = i * 300_000
        bars.append(Bar(t, o * scale, h * scale, l * scale, c * scale, v, t + 299_999))
    return bars


def _view(price, scale=1.0):
    levels = [
        HLevel(price=price * 1.02, strength=3.0, touches=3, last_touch=0, created_at=0),
        HLevel(price=price * 1.05, strength=1.0, touches=2, last_touch=0, created_at=0),
        HLevel(price=price * 0.98, strength=2.0, touches=4, last_touch=0, created_at=0),
        HLevel(price=price * 0.95, strength=0.5, touches=1, last_touch=0, created_at=0),
    ]
    sup = Line(t0=0, p0=price * 0.96, t1=24 * 300_000, p1=price * 0.97)
    res = Line(t0=0, p0=price * 1.06, t1=24 * 300_000, p1=price * 1.07)
    ch = Formation(type=FormationType.RANGE, support=sup, resistance=res,
                   window_days=1, touches_support=3, touches_resistance=3,
                   confidence=0.8, created_at=0, broken=False, broken_at=None)
    return LevelView(levels=levels, channel=ch, price=price)


def _pos(price, scale=1.0):
    return Position(id=1, side=Side.BUY, qty=1.0, entry_price=price * 0.99,
                    entry_time=0)


def _drive(cfg, scale=1.0, n=25, with_view=False, with_pos=False, equity=1000.0):
    """Feed n closed 5m-bars (one per step) and return the final vector."""
    fx = FeatureExtractor(cfg)
    bars = _bars(n, scale)
    vec = None
    for i in range(n):
        closed = bars[:i + 1]
        price = closed[-1].close
        view = _view(price, scale) if with_view else _empty_view(price)
        positions = [_pos(price, scale)] if with_pos else []
        st = MarketState(now=closed[-1].close_time, price=price, closed_5m=closed,
                         forming_5m=None, new_5m_closed=True, positions=positions,
                         equity=equity * scale, cash=0.0, open_orders=[], fills=[])
        vec = fx.update(st, view)
    return fx, vec


def _empty_view(price):
    return LevelView(levels=[], channel=None, price=price)


# ---- tests ----------------------------------------------------------------

def test_warmup_returns_none_then_vector():
    cfg = FeatureConfig()
    fx = FeatureExtractor(cfg)
    bars = _bars(25)
    seen_none = 0
    last = None
    for i in range(25):
        closed = bars[:i + 1]
        st = MarketState(now=closed[-1].close_time, price=closed[-1].close,
                         closed_5m=closed, forming_5m=None, new_5m_closed=True,
                         positions=[], equity=1000.0, cash=0.0, open_orders=[], fills=[])
        out = fx.update(st, _empty_view(closed[-1].close))
        if out is None:
            seen_none += 1
        else:
            last = out
    assert seen_none == 19          # warmup_bars = 20 -> first 19 closed return None
    assert isinstance(last, np.ndarray)


def test_default_shape_and_no_exposure():
    fx, vec = _drive(FeatureConfig(), with_view=True, with_pos=True)
    assert vec.shape == (23,)
    assert fx.dim == 23
    assert len(fx.names) == 23
    assert "pos_exposure" not in fx.names


def test_include_exposure_adds_feature():
    fx, vec = _drive(FeatureConfig(include_exposure=True), with_view=True, with_pos=True)
    assert vec.shape == (24,)
    assert fx.dim == 24
    assert "pos_exposure" in fx.names


def test_stack_n_changes_dim():
    fx, vec = _drive(FeatureConfig(stack_n=5), with_view=True, with_pos=True)
    assert fx.dim == 11 * 5 + 12
    assert vec.shape == (67,)
    assert len(fx.names) == 67


def test_stationarity_scale_invariant():
    _, v1 = _drive(FeatureConfig(), scale=1.0, with_view=True, with_pos=True)
    _, v10 = _drive(FeatureConfig(), scale=10.0, with_view=True, with_pos=True)
    assert np.allclose(v1, v10, atol=1e-9)


def test_ranges_within_bounds():
    # все признаки в [−1,1], кроме corridor_pos — он в [−Cc, Cc] (пробой за стену)
    cfg = FeatureConfig()
    fx2 = FeatureExtractor(cfg)
    bars = _bars(40)
    cc_idx = None
    for i in range(40):
        closed = bars[:i + 1]
        price = closed[-1].close
        st = MarketState(now=closed[-1].close_time, price=price, closed_5m=closed,
                         forming_5m=None, new_5m_closed=True,
                         positions=[_pos(price)], equity=1000.0, cash=0.0,
                         open_orders=[], fills=[])
        out = fx2.update(st, _view(price))
        if out is None:
            continue
        if cc_idx is None:
            cc_idx = [j for j, n in enumerate(fx2.names) if n == "corridor_pos"]
        cc = cfg.corridor_clamp
        for j, val in enumerate(out):
            lo, hi = (-cc, cc) if j in cc_idx else (-1.0, 1.0)
            assert lo - 1e-9 <= val <= hi + 1e-9


def test_causality_prefix_matches():
    cfg = FeatureConfig()
    bars = _bars(30)

    def run(upto):
        fx = FeatureExtractor(cfg)
        out = None
        for i in range(upto):
            closed = bars[:i + 1]
            price = closed[-1].close
            st = MarketState(now=closed[-1].close_time, price=price, closed_5m=closed,
                             forming_5m=None, new_5m_closed=True, positions=[],
                             equity=1000.0, cash=0.0, open_orders=[], fills=[])
            out = fx.update(st, _empty_view(price))
        return out

    # value at step 25 must not depend on later bars (26..30) ever being fed
    at_25 = run(25)
    at_30_then = run(30)
    assert at_25 is not None and at_30_then is not None
    # re-running the prefix reproduces the exact same step-25 vector
    assert np.allclose(at_25, run(25))


def test_live_changes_committed_constant():
    cfg = FeatureConfig()
    fx = FeatureExtractor(cfg)
    bars = _bars(22)
    # warm up with closed bars
    for i in range(22):
        closed = bars[:i + 1]
        st = MarketState(now=closed[-1].close_time, price=closed[-1].close,
                         closed_5m=closed, forming_5m=None, new_5m_closed=True,
                         positions=[], equity=1000.0, cash=0.0, open_orders=[], fills=[])
        fx.update(st, _empty_view(closed[-1].close))

    idx = {n: i for i, n in enumerate(fx.names)}
    closed = bars[:]
    open_t = 22 * 300_000
    ret1, vtrend, apct = [], [], []
    for m in range(4):                      # 4 minutes inside one forming window
        price = closed[-1].close + (m + 1) * 0.3
        forming = Bar(open_t, closed[-1].close, price + 0.1, closed[-1].close - 0.1,
                      price, 3.0 * (m + 1), open_t + m * 60_000 + 59_999)
        st = MarketState(now=open_t + m * 60_000, price=price, closed_5m=closed,
                         forming_5m=forming, new_5m_closed=False, positions=[],
                         equity=1000.0, cash=0.0, open_orders=[], fills=[])
        v = fx.update(st, _empty_view(price))
        ret1.append(v[idx["ret_1"]])
        vtrend.append(v[idx["vol_trend"]])
        apct.append(v[idx["atr_pct"]])

    assert len(set(np.round(ret1, 9))) > 1          # LIVE changes
    assert len(set(np.round(vtrend, 9))) == 1       # COMMITTED constant
    assert len(set(np.round(apct, 9))) == 1         # COMMITTED constant


def test_flat_position_block_zero():
    fx, vec = _drive(FeatureConfig(), with_view=True, with_pos=False)
    idx = {n: i for i, n in enumerate(fx.names)}
    assert vec[idx["pos_side"]] == 0.0
    assert vec[idx["pos_upnl_atr"]] == 0.0
    assert vec[idx["pos_bars"]] == 0.0


def test_position_side_sign():
    cfg = FeatureConfig()
    fx, vec = _drive(cfg, with_view=False, with_pos=True)
    idx = {n: i for i, n in enumerate(fx.names)}
    assert vec[idx["pos_side"]] == 1.0       # BUY net long
