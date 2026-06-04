from engine.orders import Side, OrderType, OrderStatus, Order, Fill, Position, Trade

def test_order_defaults():
    o = Order(id=1, side=Side.BUY, price=0.1, qty=100.0)
    assert o.type == OrderType.LIMIT
    assert o.status == OrderStatus.OPEN
    assert o.reduce_only is False
    assert o.target_position_id is None
    assert o.tag == ""

def test_fill_carries_intent():
    f = Fill(order_id=1, side=Side.SELL, price=0.2, qty=50.0, fee=0.022,
             time=1000, tag="exit", reduce_only=True, target_position_id=7)
    assert f.reduce_only is True
    assert f.target_position_id == 7

def test_position_and_trade_construct():
    p = Position(id=1, side=Side.BUY, qty=100.0, entry_price=0.1, entry_time=0)
    assert p.realized_pnl == 0.0 and p.fees_paid == 0.0
    t = Trade(side=Side.BUY, qty=100.0, entry_time=0, entry_price=0.1,
              exit_time=60000, exit_price=0.11, fees=0.044, pnl=1.0,
              mae=-0.5, mfe=1.2, entry_tag="in", exit_tag="out")
    assert t.pnl == 1.0
