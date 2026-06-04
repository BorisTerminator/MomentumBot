from collections import deque

from engine.config import SimConfig
from engine.state import Bar, FormingBar, MarketState
from engine.portfolio import Portfolio

FIVE_MIN_MS = 300_000


class Simulator:
    def __init__(self, bars_1m: list[Bar], config: SimConfig):
        self._bars = bars_1m
        self.config = config
        self._i = 0
        self._closed_5m = deque(maxlen=config.lookback_5m)
        self._forming = FormingBar()
        self._portfolio = Portfolio(config.starting_capital)

    def done(self) -> bool:
        return self._i >= len(self._bars)

    def step(self) -> MarketState:
        bar = self._bars[self._i]
        self._i += 1

        # накопление формирующегося 5m-бара (только минутки до now)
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
            open_orders=[],
            fills=[],
        )
