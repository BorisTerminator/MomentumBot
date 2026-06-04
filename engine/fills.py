from engine.orders import Order, Fill, Side
from engine.state import Bar


def resolve_fills(bar: Bar, orders: list[Order], maker_fee: float) -> list[Fill]:
    """Честное разрешение лимитных ордеров против одной 1m-свечи.

    Лимитка исполняется только при СТРОГОМ проникновении (не касании):
    BUY  -> bar.low  < price,  SELL -> bar.high > price.
    Fill по цене лимита, комиссия maker от ноционала.
    """
    fills: list[Fill] = []
    for o in orders:
        penetrated = (
            (o.side == Side.BUY and bar.low < o.price)
            or (o.side == Side.SELL and bar.high > o.price)
        )
        if not penetrated:
            continue
        fee = o.price * o.qty * maker_fee
        fills.append(Fill(
            order_id=o.id, side=o.side, price=o.price, qty=o.qty,
            fee=fee, time=bar.close_time, tag=o.tag,
            reduce_only=o.reduce_only, target_position_id=o.target_position_id,
        ))
    return fills
