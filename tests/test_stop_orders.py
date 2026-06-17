from engine.state import Bar
from engine.config import SimConfig
from engine.simulator import Simulator
from engine.orders import Order, Side, OrderType


def _bar(i, o, h, l, c, v=1.0):
    t = i * 60_000
    return Bar(open_time=t, open=o, high=h, low=l, close=c, volume=v,
               close_time=t + 59_999)


def test_long_stop_triggers_on_low_touch():
    # лонг открыт; стоп-sell на 0.095, бар проваливает low=0.094 -> срабатывает
    bars = [_bar(0, 0.10, 0.10, 0.10, 0.10), _bar(1, 0.10, 0.10, 0.094, 0.096)]
    sim = Simulator(bars, SimConfig(maker_fee=0.0, taker_fee=0.0, slippage=0.0))
    sim.step()
    sim.submit([Order(id=1, side=Side.SELL, price=0.095, qty=100.0,
                      type=OrderType.STOP, reduce_only=False)])
    s1 = sim.step()
    assert len(s1.fills) == 1
    assert s1.fills[0].price == 0.095            # коснулись стопа внутри бара


def test_long_stop_not_triggered_above():
    bars = [_bar(0, 0.10, 0.10, 0.10, 0.10), _bar(1, 0.10, 0.101, 0.0951, 0.10)]
    sim = Simulator(bars, SimConfig(maker_fee=0.0, taker_fee=0.0, slippage=0.0))
    sim.step()
    sim.submit([Order(id=1, side=Side.SELL, price=0.095, qty=100.0,
                      type=OrderType.STOP)])
    s1 = sim.step()
    assert s1.fills == []                         # low 0.0951 > 0.095 -> не задело


def test_short_stop_triggers_on_high_touch():
    bars = [_bar(0, 0.10, 0.10, 0.10, 0.10), _bar(1, 0.10, 0.106, 0.10, 0.104)]
    sim = Simulator(bars, SimConfig(maker_fee=0.0, taker_fee=0.0, slippage=0.0))
    sim.step()
    sim.submit([Order(id=1, side=Side.BUY, price=0.105, qty=100.0,
                      type=OrderType.STOP)])
    s1 = sim.step()
    assert len(s1.fills) == 1
    assert s1.fills[0].price == 0.105


def test_stop_gap_fills_at_open_worse_than_stop():
    # гэп вниз сквозь стоп: open=0.090 < стоп 0.095 -> исполняемся по open (хуже)
    bars = [_bar(0, 0.10, 0.10, 0.10, 0.10), _bar(1, 0.090, 0.092, 0.088, 0.091)]
    sim = Simulator(bars, SimConfig(maker_fee=0.0, taker_fee=0.0, slippage=0.0))
    sim.step()
    sim.submit([Order(id=1, side=Side.SELL, price=0.095, qty=100.0,
                      type=OrderType.STOP)])
    s1 = sim.step()
    assert s1.fills[0].price == 0.090             # min(stop, open) = open


def test_stop_uses_taker_fee_and_slippage():
    bars = [_bar(0, 0.10, 0.10, 0.10, 0.10), _bar(1, 0.10, 0.10, 0.094, 0.096)]
    sim = Simulator(bars, SimConfig(maker_fee=0.0, taker_fee=0.001, slippage=0.002))
    sim.step()
    sim.submit([Order(id=1, side=Side.SELL, price=0.095, qty=100.0,
                      type=OrderType.STOP)])
    s1 = sim.step()
    px = 0.095 * (1.0 - 0.002)                     # стоп лонга -> неблагоприятный слиппедж
    assert abs(s1.fills[0].price - px) < 1e-12
    assert abs(s1.fills[0].fee - px * 100.0 * 0.001) < 1e-12
