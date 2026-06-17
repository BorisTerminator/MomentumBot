from dataclasses import dataclass
from enum import Enum
from typing import Optional


class Side(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    LIMIT = "limit"
    MARKET = "market"
    STOP = "stop"       # стоп-маркет: триггерится по касанию цены, наливается как тейкер


class OrderStatus(Enum):
    OPEN = "open"
    FILLED = "filled"
    CANCELLED = "cancelled"


@dataclass
class Order:
    id: int
    side: Side
    price: float
    qty: float
    type: OrderType = OrderType.LIMIT
    status: OrderStatus = OrderStatus.OPEN
    reduce_only: bool = False
    target_position_id: Optional[int] = None
    tag: str = ""


@dataclass
class Fill:
    order_id: int
    side: Side
    price: float
    qty: float
    fee: float
    time: int
    tag: str = ""
    reduce_only: bool = False
    target_position_id: Optional[int] = None


@dataclass
class Position:
    id: int
    side: Side
    qty: float
    entry_price: float
    entry_time: int
    tag: str = ""
    realized_pnl: float = 0.0
    fees_paid: float = 0.0
    mae: float = 0.0          # максимально неблагоприятная экскурсия (<=0)
    mfe: float = 0.0          # максимально благоприятная экскурсия (>=0)
    orig_qty: float = 0.0     # исходное количество (для журнала)
    last_exit_price: float = 0.0
    last_exit_time: int = 0


@dataclass
class Trade:
    side: Side
    qty: float
    entry_time: int
    entry_price: float
    exit_time: int
    exit_price: float
    fees: float
    pnl: float
    mae: float
    mfe: float
    entry_tag: str = ""
    exit_tag: str = ""
