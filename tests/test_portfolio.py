from engine.portfolio import Portfolio
from engine.orders import Fill, Side

def _fill(side, price, qty, fee, t=0, reduce_only=False, target=None, tag=""):
    return Fill(order_id=0, side=side, price=price, qty=qty, fee=fee, time=t,
                tag=tag, reduce_only=reduce_only, target_position_id=target)

def test_open_long_creates_position_and_pays_fee():
    p = Portfolio(starting_capital=1000.0)
    p.apply_fill(_fill(Side.BUY, 0.10, 100.0, fee=0.022))   # notional 10
    assert len(p.positions) == 1
    pos = p.positions[0]
    assert pos.side == Side.BUY and pos.qty == 100.0
    assert p.cash == 1000.0 - 0.022
    # цена не двигалась -> unrealized 0 -> equity == cash
    assert p.equity(0.10) == 1000.0 - 0.022

def test_round_trip_fee_is_0_44_percent():
    p = Portfolio(starting_capital=1000.0)
    p.apply_fill(_fill(Side.BUY, 0.10, 100.0, fee=0.10*100*0.0022))
    pos_id = p.positions[0].id
    p.apply_fill(_fill(Side.SELL, 0.10, 100.0, fee=0.10*100*0.0022,
                       reduce_only=True, target=pos_id))
    assert p.positions == []          # закрыто
    assert len(p.trades) == 1
    # PnL = 0, суммарная комиссия = 0.44% от ноционала 10 = 0.044
    assert abs(p.trades[0].fees - 0.044) < 1e-12
    assert abs(p.equity(0.10) - (1000.0 - 0.044)) < 1e-12

def test_long_profit_realized():
    p = Portfolio(starting_capital=1000.0)
    p.apply_fill(_fill(Side.BUY, 0.10, 100.0, fee=0.0))
    pid = p.positions[0].id
    p.apply_fill(_fill(Side.SELL, 0.11, 100.0, fee=0.0, reduce_only=True, target=pid))
    # PnL = (0.11-0.10)*100 = 1.0
    assert abs(p.trades[0].pnl - 1.0) < 1e-12
    assert abs(p.cash - 1001.0) < 1e-12

def test_hedge_long_and_short_coexist():
    p = Portfolio(starting_capital=1000.0)
    p.apply_fill(_fill(Side.BUY, 0.10, 100.0, fee=0.0))
    p.apply_fill(_fill(Side.SELL, 0.10, 100.0, fee=0.0))  # reduce_only=False -> новый шорт-лот
    assert len(p.positions) == 2
    sides = {pos.side for pos in p.positions}
    assert sides == {Side.BUY, Side.SELL}
    # при цене 0.11: long +1.0, short -1.0 -> equity == cash
    assert abs(p.equity(0.11) - p.cash) < 1e-12

def test_partial_close_reduces_qty():
    p = Portfolio(starting_capital=1000.0)
    p.apply_fill(_fill(Side.BUY, 0.10, 100.0, fee=0.0))
    pid = p.positions[0].id
    p.apply_fill(_fill(Side.SELL, 0.11, 40.0, fee=0.0, reduce_only=True, target=pid))
    assert len(p.positions) == 1
    assert abs(p.positions[0].qty - 60.0) < 1e-12
    assert p.trades == []             # позиция ещё открыта
    assert abs(p.positions[0].realized_pnl - 0.4) < 1e-12  # (0.11-0.10)*40
