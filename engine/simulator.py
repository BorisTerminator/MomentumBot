import random
from collections import deque

from engine.config import SimConfig, EpisodeConfig
from engine.state import Bar, FormingBar, MarketState
from engine.portfolio import Portfolio
from engine.fills import resolve_fills
from engine.orders import Order, OrderStatus

FIVE_MIN_MS = 300_000


class Simulator:
    def __init__(self, bars_1m: list[Bar], config: SimConfig,
                 episode_config: EpisodeConfig | None = None):
        self._bars = bars_1m
        self.config = config
        self.episode_config = episode_config or EpisodeConfig()
        # границы текущего «эпизода» в индексах 1m-баров.
        # По умолчанию эпизод = весь ряд (обычный сквозной прогон).
        self._start = 0            # с какого бара начинается прокрутка (вкл. прогрев)
        self._episode_start = 0    # с какого бара начинается ЖИВОЙ эпизод (после прогрева)
        self._end = len(bars_1m)   # граница done()
        self._init_state()

    def _init_state(self) -> None:
        """Сбрасывает изменяемое состояние движка (портфель, буферы, ордера).
        Курсор `_i` ставится на начало текущего отрезка `_start`."""
        self._i = self._start
        self._closed_5m = deque(maxlen=self.config.lookback_5m)
        self._forming = FormingBar()
        self._portfolio = Portfolio(self.config.starting_capital)
        self._open_orders: list[Order] = []
        self._pending: list[Order] = []
        self._cancels: set[int] = set()

    # ------------------------------------------------------------ эпизоды (Шаг 5)

    @property
    def n_train(self) -> int:
        """Число 1m-баров в обучающей части (валидация отрезана с конца)."""
        n = len(self._bars)
        return n - int(n * self.episode_config.val_frac)

    @property
    def episode_start(self) -> int:
        """Индекс 1m-бара, с которого начинается живой эпизод (конец прогрева)."""
        return self._episode_start

    @property
    def in_warmup(self) -> bool:
        """True, пока движок прокручивает прогрев перед живым эпизодом."""
        return self._i < self._episode_start

    def random_episode(self, rng: random.Random | None = None) -> tuple[int, int, int]:
        """Выбирает СЛУЧАЙНЫЙ старт эпизода в train-части и сбрасывает движок.

        Старт — любая закрывшаяся 5m-свеча из train, КРОМЕ:
          * первых `warmup_bars` (нужна история слева для прогрева индикаторов);
          * последнего дня train (`last_day_guard` — данных может не хватить).
        Внутри диапазона старт выбирается равномерно случайно — пусть агент учится
        принимать решения в любой точке рынка.

        Возвращает (warmup_start, episode_start, end) в индексах 1m-баров и
        ставит курсор на `warmup_start`.
        """
        rng = rng or random
        ep = self.episode_config
        lo = ep.warmup_bars
        hi = self.n_train - ep.last_day_guard
        if hi <= lo:
            raise ValueError(
                "Недостаточно данных для эпизода: уменьшите warmup_bars/val_frac "
                f"(lo={lo}, hi={hi})")
        start = rng.randrange(lo, hi)
        # выравниваем на начало новой 5m-свечи (предыдущая 5m только что закрылась)
        while start < hi and self._bars[start].open_time % FIVE_MIN_MS != 0:
            start += 1
        self._episode_start = start
        self._start = start - ep.warmup_bars
        self._end = min(start + ep.episode_bars, self.n_train)
        self._init_state()
        return self._start, self._episode_start, self._end

    def reset_full(self) -> None:
        """Сброс на ВЕСЬ ряд (эпизод = все бары), курсор в начало.
        Для детерминированной оценки/валидации (без случайного старта)."""
        self._start = 0
        self._episode_start = 0
        self._end = len(self._bars)
        self._init_state()

    def done(self) -> bool:
        return self._i >= self._end

    @property
    def trades(self) -> list:
        """Журнал закрытых сделок (list[Trade])."""
        return self._portfolio.trades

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
        fills = resolve_fills(bar, self._open_orders, self.config.maker_fee,
                              self.config.taker_fee, self.config.slippage)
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
