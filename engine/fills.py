from engine.orders import Order, Fill, Side, OrderType
from engine.state import Bar


def resolve_fills(bar: Bar, orders: list[Order], maker_fee: float,
                  taker_fee: float = 0.0, slippage: float = 0.0) -> list[Fill]:
    """Честное разрешение ордеров против одной 1m-свечи.

    LIMIT (мейкер): исполняется только при СТРОГОМ проникновении (не касании):
      BUY  -> bar.low  < price,  SELL -> bar.high > price.
      Fill по цене лимита, комиссия maker от ноционала.

    MARKET (тейкер): исполняется БЕЗУСЛОВНО на этом баре (он уже стал активным со
      следующего шага после подачи -> no-lookahead сохранён). Fill по `open` с
      неблагоприятным проскальзыванием: BUY -> open*(1+slippage), SELL -> open*(1-slippage).
      Комиссия taker от ноционала. Гарантия выхода = пессимистичная (честная) модель стопа.
    """
    fills: list[Fill] = []
    for o in orders:
        if o.type == OrderType.MARKET:
            if o.side == Side.BUY:
                px = bar.open * (1.0 + slippage)
            else:
                px = bar.open * (1.0 - slippage)
            fee = px * o.qty * taker_fee
        else:
            penetrated = (
                (o.side == Side.BUY and bar.low < o.price)
                or (o.side == Side.SELL and bar.high > o.price)
            )
            if not penetrated:
                continue
            px = o.price
            fee = px * o.qty * maker_fee
        fills.append(Fill(
            order_id=o.id, side=o.side, price=px, qty=o.qty,
            fee=fee, time=bar.close_time, tag=o.tag,
            reduce_only=o.reduce_only, target_position_id=o.target_position_id,
        ))
    return fills
