from engine.state import Bar
from engine.config import SimConfig
from engine.simulator import Simulator
from engine.orders import Order, Side, OrderStatus, OrderType

def _bar(i, o, h, l, c, v=1.0):
    t = i * 60_000
    return Bar(open_time=t, open=o, high=h, low=l, close=c, volume=v,
               close_time=t + 59_999)

def test_order_does_not_fill_on_already_seen_bar():
    # bar0 проникает 0.099 (low 0.095); bar1 НЕ проникает (low 0.10)
    bars = [_bar(0, 0.10, 0.10, 0.095, 0.10), _bar(1, 0.10, 0.10, 0.10, 0.10)]
    sim = Simulator(bars, SimConfig(maker_fee=0.0))
    s0 = sim.step()                                  # увидели bar0
    sim.submit([Order(id=1, side=Side.BUY, price=0.099, qty=100.0)])
    s1 = sim.step()                                  # bar1 не проникает
    assert s1.fills == []                             # не заполнилось задним числом
    assert s1.positions == []

def test_order_fills_on_next_bar_when_penetrated():
    bars = [_bar(0, 0.10, 0.10, 0.10, 0.10), _bar(1, 0.10, 0.10, 0.095, 0.098)]
    sim = Simulator(bars, SimConfig(maker_fee=0.0))
    sim.step()
    sim.submit([Order(id=1, side=Side.BUY, price=0.099, qty=100.0)])
    s1 = sim.step()
    assert len(s1.fills) == 1
    assert len(s1.positions) == 1 and s1.positions[0].side == Side.BUY

def test_round_trip_equity_matches_fee():
    # вход и выход по 0.10, qty 100 -> ноционал 10, RT комиссия 0.0044*10 = 0.044
    bars = [_bar(0, 0.10, 0.10, 0.10, 0.10),
            _bar(1, 0.10, 0.10, 0.098, 0.10),   # buy 0.099 fills (low 0.098 < 0.099)
            _bar(2, 0.10, 0.105, 0.10, 0.10)]   # sell 0.101 fills (high 0.105 > 0.101)
    sim = Simulator(bars, SimConfig(maker_fee=0.0022, starting_capital=1000.0))
    sim.step()
    sim.submit([Order(id=1, side=Side.BUY, price=0.099, qty=100.0)])
    s1 = sim.step()
    pid = s1.positions[0].id
    sim.submit([Order(id=2, side=Side.SELL, price=0.101, qty=100.0,
                      reduce_only=True, target_position_id=pid, tag="exit")])
    s2 = sim.step()
    assert s2.positions == []
    # PnL = (0.101-0.099)*100 = 0.2; комиссии = 0.099*100*0.0022 + 0.101*100*0.0022
    expected_fees = 0.099 * 100 * 0.0022 + 0.101 * 100 * 0.0022
    assert abs(s2.equity - (1000.0 + 0.2 - expected_fees)) < 1e-9

def test_cancel_removes_order():
    bars = [_bar(0, 0.10, 0.10, 0.10, 0.10), _bar(1, 0.10, 0.10, 0.095, 0.10)]
    sim = Simulator(bars, SimConfig(maker_fee=0.0))
    sim.step()
    sim.submit([Order(id=1, side=Side.BUY, price=0.099, qty=100.0)])
    sim.cancel(1)
    s1 = sim.step()
    assert s1.fills == [] and s1.positions == []

def test_filled_order_marked_filled():
    bars = [_bar(0, 0.10, 0.10, 0.10, 0.10), _bar(1, 0.10, 0.10, 0.095, 0.098)]
    sim = Simulator(bars, SimConfig(maker_fee=0.0))
    sim.step()
    o = Order(id=1, side=Side.BUY, price=0.099, qty=100.0)
    sim.submit([o])
    sim.step()
    assert o.status == OrderStatus.FILLED

def test_market_order_no_lookahead_fills_next_bar_open():
    # подаём market после bar0; наливается на bar1 по его open ± slippage, не на bar0
    bars = [_bar(0, 0.100, 0.100, 0.100, 0.100), _bar(1, 0.102, 0.103, 0.101, 0.102)]
    sim = Simulator(bars, SimConfig(maker_fee=0.0, taker_fee=0.0005, slippage=0.001))
    s0 = sim.step()                                  # увидели bar0
    assert s0.fills == []
    sim.submit([Order(id=1, side=Side.BUY, price=0.0, qty=100.0, type=OrderType.MARKET)])
    s1 = sim.step()                                  # наливается на bar1 open
    assert len(s1.fills) == 1
    assert s1.fills[0].price == 0.102 * (1.0 + 0.001)
    assert len(s1.positions) == 1 and s1.positions[0].side == Side.BUY
