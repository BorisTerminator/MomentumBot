from engine.state import Bar
from engine.orders import Order, Side, OrderType
from engine.fills import resolve_fills

def _bar(o, h, l, c, t=240000):
    # close_time = open_time + 59_999; open_time chosen so it closes a 5m bar by default
    return Bar(open_time=t, open=o, high=h, low=l, close=c, volume=1000.0,
               close_time=t + 59_999)

def test_buy_limit_fills_on_strict_penetration():
    bar = _bar(0.10, 0.10, 0.095, 0.098)   # low 0.095 < 0.099
    o = Order(id=1, side=Side.BUY, price=0.099, qty=100.0)
    fills = resolve_fills(bar, [o], maker_fee=0.0022)
    assert len(fills) == 1
    f = fills[0]
    assert f.price == 0.099 and f.qty == 100.0
    assert f.fee == 0.099 * 100.0 * 0.0022
    assert f.time == bar.close_time

def test_buy_limit_touch_does_not_fill():
    bar = _bar(0.10, 0.10, 0.099, 0.0995)  # low == price, no strict penetration
    o = Order(id=1, side=Side.BUY, price=0.099, qty=100.0)
    assert resolve_fills(bar, [o], maker_fee=0.0022) == []

def test_buy_limit_gap_through_fills_at_limit():
    bar = _bar(0.090, 0.092, 0.089, 0.091)  # opens below limit -> low < price
    o = Order(id=1, side=Side.BUY, price=0.099, qty=100.0)
    fills = resolve_fills(bar, [o], maker_fee=0.0022)
    assert len(fills) == 1 and fills[0].price == 0.099

def test_sell_limit_mirror():
    bar = _bar(0.10, 0.105, 0.10, 0.103)   # high 0.105 > 0.101
    o = Order(id=2, side=Side.SELL, price=0.101, qty=50.0)
    fills = resolve_fills(bar, [o], maker_fee=0.0022)
    assert len(fills) == 1 and fills[0].side == Side.SELL

def test_intent_propagates_to_fill():
    bar = _bar(0.10, 0.10, 0.095, 0.098)
    o = Order(id=3, side=Side.SELL, price=0.099, qty=10.0,
              reduce_only=True, target_position_id=5, tag="exit")
    # sell fills when high > price; here high 0.10 > 0.099
    fills = resolve_fills(bar, [o], maker_fee=0.0022)
    assert fills[0].reduce_only is True and fills[0].target_position_id == 5
    assert fills[0].tag == "exit"

def test_sell_limit_touch_does_not_fill():
    bar = _bar(0.10, 0.101, 0.10, 0.1005)   # high == price 0.101, no strict penetration
    o = Order(id=1, side=Side.SELL, price=0.101, qty=100.0)
    assert resolve_fills(bar, [o], maker_fee=0.0022) == []

def test_sell_limit_gap_through_fills_at_limit():
    bar = _bar(0.105, 0.107, 0.104, 0.106)  # opens above limit -> high > price
    o = Order(id=1, side=Side.SELL, price=0.101, qty=100.0)
    fills = resolve_fills(bar, [o], maker_fee=0.0022)
    assert len(fills) == 1 and fills[0].price == 0.101

# --- MARKET (тейкер): безусловный fill по open ± slippage, taker-комиссия ---

def test_market_buy_fills_at_open_plus_slippage():
    bar = _bar(0.100, 0.101, 0.099, 0.1005)
    o = Order(id=1, side=Side.BUY, price=0.0, qty=100.0, type=OrderType.MARKET)
    fills = resolve_fills(bar, [o], maker_fee=0.0022, taker_fee=0.0005, slippage=0.001)
    assert len(fills) == 1
    f = fills[0]
    assert f.price == 0.100 * (1.0 + 0.001)            # хуже open для покупки
    assert f.fee == f.price * 100.0 * 0.0005           # taker, не maker

def test_market_sell_fills_at_open_minus_slippage():
    bar = _bar(0.100, 0.101, 0.099, 0.1005)
    o = Order(id=2, side=Side.SELL, price=0.0, qty=50.0, type=OrderType.MARKET)
    fills = resolve_fills(bar, [o], maker_fee=0.0022, taker_fee=0.0005, slippage=0.001)
    assert len(fills) == 1
    assert fills[0].price == 0.100 * (1.0 - 0.001)     # хуже open для продажи

def test_market_fills_unconditionally_even_without_penetration():
    # узкий бар, никакой лимит бы не проник, но market всё равно наливается
    bar = _bar(0.100, 0.1001, 0.0999, 0.100)
    o = Order(id=3, side=Side.BUY, price=0.0, qty=10.0, type=OrderType.MARKET,
              reduce_only=True, target_position_id=7, tag="stop")
    fills = resolve_fills(bar, [o], maker_fee=0.0, taker_fee=0.0005, slippage=0.0)
    assert len(fills) == 1 and fills[0].price == 0.100
    assert fills[0].reduce_only and fills[0].target_position_id == 7
    assert fills[0].tag == "stop"
