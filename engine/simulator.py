from collections import deque

from engine.config import SimConfig
from engine.state import Bar, FormingBar, MarketState
from engine.portfolio import Portfolio
from engine.fills import resolve_fills
from engine.orders import Order, OrderStatus

FIVE_MIN_MS = 300_000


class Simulator:
    def __init__(self, bars_1m: list[Bar], config: SimConfig):
        self._bars = bars_1m
        self.config = config
        self._i = 0
        self._closed_5m = deque(maxlen=config.lookback_5m)
        self._forming = FormingBar()
        self._portfolio = Portfolio(config.starting_capital)
        self._open_orders: list[Order] = []
        self._pending: list[Order] = []
        self._cancels: set[int] = set()

    def done(self) -> bool:
        return self._i >= len(self._bars)

    def submit(self, orders: list[Order]) -> None:
        """Ордера становятся активны со СЛЕДУЮЩЕГО шага (no-lookahead)."""
        self._pending.extend(orders)

    def cancel(self, order_id: int) -> None:
        self._cancels.add(order_id)

    def step(self) -> MarketState:
        bar = self._bars[self._i]
        self._i += 1

        # 1. активируем отложенные ордера (поданы после прошлого состояния)
        self._open_orders.extend(self._pending)
        self._pending = []
        # применяем отмены
        if self._cancels:
            self._open_orders = [o for o in self._open_orders
                                 if o.id not in self._cancels]
            self._cancels.clear()

        # 2. честные заполнения против текущей минутки
        fills = resolve_fills(bar, self._open_orders, self.config.maker_fee)
        for f in fills:
            self._portfolio.apply_fill(f, bar.close_time)
        if fills:
            filled = {f.order_id for f in fills}
            for o in self._open_orders:
                if o.id in filled:
                    o.status = OrderStatus.FILLED
            self._open_orders = [o for o in self._open_orders
                                 if o.id not in filled]

        # 3. накопление формирующегося 5m-бара
        self._forming.add(bar)
        new_closed = False
        if bar.open_time % FIVE_MIN_MS == 240_000:
            self._closed_5m.append(self._forming.to_bar())
            self._forming = FormingBar()
            new_closed = True

        self._portfolio.update_excursions(bar)

        return MarketState(
            now=bar.close_time,
            price=bar.close,
            closed_5m=list(self._closed_5m),
            forming_5m=self._forming.to_bar() if self._forming.has_data else None,
            new_5m_closed=new_closed,
            positions=list(self._portfolio.positions),
            equity=self._portfolio.equity(bar.close),
            cash=self._portfolio.cash,
            open_orders=list(self._open_orders),
            fills=fills,
        )
