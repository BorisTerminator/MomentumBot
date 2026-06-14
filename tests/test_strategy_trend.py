"""Детерминированные сценарии трендовой (канальной) стратегии.

Малые каналы (entry_n=10, exit_n=3), разминка в диапазоне 100±0.5. Стратегия решает
только на 5m-закрытии, поэтому важен лишь агрегированный 5m-OHLC (внутрибарный путь не
триггерит). Market-входы/выходы наливаются на следующем 1m-баре по open.
"""
from engine.state import Bar
from engine.config import SimConfig
from engine.simulator import Simulator
from engine.orders import Side
from engine.strategy.trend import TrendStrategy, TrendConfig

CFG = TrendConfig(entry_n=10, exit_n=3, allow_short=True, notional_frac=1.0, qty_step=1.0)
SCFG = SimConfig(maker_fee=0.0, taker_fee=0.0, slippage=0.0)


def _grp(i0, o, h, l, c):
    def b(i, oo, hh, ll, cc):
        t = i * 60_000
        return Bar(t, oo, hh, ll, cc, 1.0, t + 59_999)
    return [b(i0, o, o, o, o), b(i0 + 1, o, h, o, o), b(i0 + 2, o, o, l, o),
            b(i0 + 3, o, o, o, o), b(i0 + 4, o, h, l, c)]


def _bars(seq, warm=14):
    out, i = [], 0
    for _ in range(warm):
        out += _grp(i, 100, 100.5, 99.5, 100); i += 5
    for (o, h, l, c) in seq:
        out += _grp(i, o, h, l, c); i += 5
    return out


def _drive(seq, cfg=CFG):
    sim = Simulator(_bars(seq), SCFG)
    strat = TrendStrategy(cfg)
    max_pos = 0
    while not sim.done():
        state = sim.step()
        d = strat.decide(state)
        if d.submit:
            sim.submit(d.submit)
        for cid in d.cancel:
            sim.cancel(cid)
        max_pos = max(max_pos, len(state.positions))
    return sim.trades, max_pos


def test_long_breakout_then_channel_exit():
    seq = [
        (100, 102, 100, 102),       # пробой вверх (>don_hi≈100.5) -> сигнал LONG
        (102, 102.5, 101.5, 102),   # лонг налился@open=102
        (102, 102.5, 101.5, 102),
        (102, 102.5, 101.5, 102),
        (102, 102, 99, 99),         # close 99 < exit_lo(≈101.5) -> выход
        (99, 99, 98, 99),           # лонг закрыт@open=99
    ]
    trades, max_pos = _drive(seq)
    assert len(trades) == 1
    assert trades[0].side == Side.BUY
    assert max_pos <= 1


def test_short_breakout_then_channel_exit():
    seq = [
        (100, 100, 98, 98),         # пробой вниз (<don_lo≈99.5) -> сигнал SHORT
        (98, 98.5, 97.5, 98),       # шорт налился@open=98
        (98, 98.5, 97.5, 98),
        (98, 98.5, 97.5, 98),
        (98, 101, 98, 101),         # close 101 > exit_hi(≈98.5) -> выход
        (101, 102, 101, 101),       # шорт закрыт@open=101
    ]
    trades, max_pos = _drive(seq)
    assert len(trades) == 1
    assert trades[0].side == Side.SELL
    assert max_pos <= 1


def test_range_no_trade():
    seq = [(100, 100.4, 99.6, 100) for _ in range(12)]   # внутри канала, пробоя нет
    trades, max_pos = _drive(seq)
    assert len(trades) == 0
    assert max_pos == 0


def test_long_only_when_short_disabled():
    cfg = TrendConfig(entry_n=10, exit_n=3, allow_short=False,
                      notional_frac=1.0, qty_step=1.0)
    seq = [(100, 100, 98, 98), (98, 98.5, 97.5, 98), (98, 98.5, 97.5, 98)]
    trades, max_pos = _drive(seq, cfg)
    assert len(trades) == 0          # пробой вниз игнорируется
    assert max_pos == 0
