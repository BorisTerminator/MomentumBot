from engine.state import Bar
from engine.config import SimConfig
from engine.simulator import Simulator
from engine.orders import Order, Side

def _bar(i, o, h, l, c, v=1.0):
    t = i * 60_000
    return Bar(open_time=t, open=o, high=h, low=l, close=c, volume=v,
               close_time=t + 59_999)

def _run():
    # пилообразная цена: вниз к 0.099 (вход long), вверх к 0.101 (выход)
    bars = [
        _bar(0, 0.100, 0.100, 0.100, 0.100),
        _bar(1, 0.100, 0.100, 0.095, 0.098),   # long 0.099 fills
        _bar(2, 0.100, 0.105, 0.100, 0.102),   # exit 0.101 fills
    ]
    sim = Simulator(bars, SimConfig(maker_fee=0.0022, starting_capital=1000.0))
    pid = None
    equities = []
    while not sim.done():
        s = sim.step()
        equities.append(s.equity)
        if s.new_5m_closed:
            pass
        if not s.positions and pid is None and s.now == 59_999:
            sim.submit([Order(id=1, side=Side.BUY, price=0.099, qty=100.0)])
        if s.positions and pid is None:
            pid = s.positions[0].id
            sim.submit([Order(id=2, side=Side.SELL, price=0.101, qty=100.0,
                              reduce_only=True, target_position_id=pid)])
    return equities, sim

def test_end_to_end_deterministic():
    e1, sim1 = _run()
    e2, sim2 = _run()
    assert e1 == e2                       # детерминизм
    assert len(sim1._portfolio.trades) == 1
    expected_fees = 0.099 * 100 * 0.0022 + 0.101 * 100 * 0.0022
    assert abs(e1[-1] - (1000.0 + 0.2 - expected_fees)) < 1e-9
