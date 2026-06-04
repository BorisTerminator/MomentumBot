from engine.state import Bar
from engine.config import SimConfig
from engine.simulator import Simulator

def _series(n):
    """n минуток подряд от epoch 0, цена константа 0.10."""
    bars = []
    for i in range(n):
        t = i * 60_000
        bars.append(Bar(open_time=t, open=0.10, high=0.10, low=0.10,
                        close=0.10, volume=1.0, close_time=t + 59_999))
    return bars

def test_step_advances_and_reports_time():
    sim = Simulator(_series(3), SimConfig())
    s0 = sim.step()
    assert s0.now == 59_999 and s0.price == 0.10
    assert sim.done() is False

def test_5m_closes_on_fifth_minute():
    sim = Simulator(_series(6), SimConfig())
    states = [sim.step() for _ in range(6)]
    # минутки с open_time 0,60k,120k,180k,240k -> 5-я (240k) закрывает 5m
    assert states[4].new_5m_closed is True
    assert len(states[4].closed_5m) == 1
    # до этого закрытых нет
    assert all(st.new_5m_closed is False for st in states[:4])
    assert states[4].closed_5m[0].volume == 5.0   # сумма 5 минуток

def test_forming_bar_visible_before_close():
    sim = Simulator(_series(3), SimConfig())
    s0 = sim.step(); s1 = sim.step()
    assert s1.forming_5m is not None
    assert s1.forming_5m.volume == 2.0            # 2 минутки накоплено

def test_window_caps_at_lookback():
    # 11 закрытых 5m = 55 минуток; lookback=3 -> окно держит 3
    sim = Simulator(_series(55), SimConfig(lookback_5m=3))
    last = None
    while not sim.done():
        last = sim.step()
    assert len(last.closed_5m) == 3

def test_done_after_last_bar():
    sim = Simulator(_series(2), SimConfig())
    sim.step(); sim.step()
    assert sim.done() is True
