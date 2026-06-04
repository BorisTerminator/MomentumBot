from dataclasses import dataclass
from typing import Optional


@dataclass
class Bar:
    open_time: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_time: int


class FormingBar:
    """Накопитель формирующегося 5m-бара из минуток (только до текущего момента)."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._open_time = None
        self._open = None
        self._high = float("-inf")
        self._low = float("inf")
        self._close = None
        self._volume = 0.0
        self._last_close_time = None

    @property
    def has_data(self) -> bool:
        return self._open_time is not None

    def add(self, bar: "Bar") -> None:
        if self._open_time is None:
            self._open_time = bar.open_time
            self._open = bar.open
        self._high = max(self._high, bar.high)
        self._low = min(self._low, bar.low)
        self._close = bar.close
        self._volume += bar.volume
        self._last_close_time = bar.close_time

    def to_bar(self) -> "Bar":
        if not self.has_data:
            raise RuntimeError("FormingBar has no data")
        return Bar(open_time=self._open_time, open=self._open, high=self._high,
                   low=self._low, close=self._close, volume=self._volume,
                   close_time=self._last_close_time)


@dataclass
class MarketState:
    now: int
    price: float
    closed_5m: list                  # list[Bar], последние N закрытых
    forming_5m: Optional[Bar]
    new_5m_closed: bool
    positions: list                  # list[Position]
    equity: float
    cash: float
    open_orders: list                # list[Order]
    fills: list                      # list[Fill] на этом шаге
