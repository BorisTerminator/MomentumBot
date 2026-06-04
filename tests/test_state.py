from engine.state import Bar, FormingBar, MarketState

def _bar(t, o, h, l, c, v):
    return Bar(open_time=t, open=o, high=h, low=l, close=c, volume=v,
               close_time=t + 59_999)

def test_forming_accumulates_volume_and_extremes():
    fb = FormingBar()
    assert fb.has_data is False
    fb.add(_bar(0,      0.10, 0.11, 0.099, 0.105, 100.0))
    fb.add(_bar(60000,  0.105, 0.107, 0.10, 0.101, 50.0))
    bar = fb.to_bar()
    assert bar.open == 0.10           # первая минутка
    assert bar.close == 0.101         # последняя минутка
    assert bar.high == 0.11           # max
    assert bar.low == 0.099           # min
    assert bar.volume == 150.0        # сумма
    assert bar.open_time == 0

def test_forming_reset_clears():
    fb = FormingBar()
    fb.add(_bar(0, 0.10, 0.11, 0.099, 0.105, 100.0))
    fb.reset()
    assert fb.has_data is False

def test_marketstate_holds_fields():
    s = MarketState(now=59_999, price=0.10, closed_5m=[], forming_5m=None,
                    new_5m_closed=False, positions=[], equity=1000.0,
                    cash=1000.0, open_orders=[], fills=[])
    assert s.equity == 1000.0 and s.new_5m_closed is False
