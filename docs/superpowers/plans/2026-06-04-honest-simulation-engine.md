# Honest Simulation Engine — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Построить честный движок-среду симуляции (step = 1 минута), исполняющий лимитные ордера без lookahead, с портфелем независимых позиций (хедж), — фундамент для уровней и стратегии.

**Architecture:** Событийный движок «бар за баром» по 1m-данным. Стратегия — внешний слой: читает `MarketState`, ставит/снимает ордера. 5m-бары собираются из минуток (накопление формирующегося бара). Lookahead невозможен по конструкции: состояние отдаёт только закрытые 5m + текущую цену, ордер активен лишь со следующего шага.

**Tech Stack:** Python 3.12, `pytest`, стандартная библиотека (`dataclasses`, `enum`, `collections.deque`), `pandas` только в загрузчике CSV.

Спек: [docs/superpowers/specs/2026-06-04-honest-simulation-engine-design.md](../specs/2026-06-04-honest-simulation-engine-design.md)

---

## Conventions & File Structure

Имена и сигнатуры — единые на весь план (нарушение = баг):

| Файл | Ответственность | Главные имена |
|---|---|---|
| `engine/config.py` | Гиперпараметры | `SimConfig` |
| `engine/orders.py` | Типы данных | `Side`, `OrderType`, `OrderStatus`, `Order`, `Fill`, `Position`, `Trade` |
| `engine/fills.py` | Чистое разрешение fills | `resolve_fills(bar, orders, maker_fee)` |
| `engine/portfolio.py` | Учёт позиций/эквити | `Portfolio` |
| `engine/state.py` | Бары и состояние | `Bar`, `FormingBar`, `MarketState` |
| `engine/simulator.py` | Step-машина | `Simulator` |
| `engine/loader.py` | Загрузка/валидация CSV | `load_1m`, `validate_1m`, `cross_check_5m`, `GapReport` |

> **Замечание по структуре (Windows):** на регистронезависимой ФС top-level `Data/` (папка пользователя с CSV, не трекается) совпадает с `data/`. Поэтому отдельного пакета `data/` НЕ создаём — загрузчик живёт в `engine/loader.py`. Весь наш код — под `engine/`.

Константы времени: `ONE_MIN_MS = 60_000`, `FIVE_MIN_MS = 300_000`.
Признак «1m-бар закрывает 5m-бар»: `bar.open_time % FIVE_MIN_MS == 240_000`.

Соглашение по ордерам (поддержка хеджа и частичного закрытия):
- `reduce_only=False` → fill **открывает новую позицию** на своей стороне (BUY→лонг-лот, SELL→шорт-лот; лонг и шорт сосуществуют = хедж).
- `reduce_only=True, target_position_id=<id>` → fill **уменьшает/закрывает** конкретную позицию (частичное закрытие, если qty < остатка).

Учёт (перп, по PnL): `cash = starting_capital + Σreal_pnl − Σfees`; `equity = cash + Σunrealized(open positions, price)`. Ноционал = `price*qty`, комиссия = `notional*maker_fee`.

---

### Task 1: Project scaffolding

**Files:**
- Create: `engine/__init__.py`, `data/__init__.py`, `tests/__init__.py`
- Create: `conftest.py`
- Create: `.gitignore`
- Create: `tests/test_sanity.py`

- [ ] **Step 1: Create package dirs and empty init files**

`engine/__init__.py`, `data/__init__.py`, `tests/__init__.py` — пустые файлы.

`conftest.py` (пустой; присутствие в корне добавляет корень в `sys.path`, чтобы `import engine` работал):

```python
# Корневой conftest.py делает корень проекта импортируемым для pytest.
```

`.gitignore`:

```gitignore
__pycache__/
*.pyc
.pytest_cache/
.venv/
*.csv
data_cache/
```

- [ ] **Step 2: Write a sanity test**

`tests/test_sanity.py`:

```python
def test_python_runs():
    assert 1 + 1 == 2
```

- [ ] **Step 3: Run it**

Run: `python -m pytest tests/test_sanity.py -v`
Expected: PASS (1 passed).

- [ ] **Step 4: Init git and feature branch, commit**

```bash
git init
git checkout -b feat/sim-engine
git add engine data tests conftest.py .gitignore
git commit -m "chore: project scaffolding for sim engine

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 2: SimConfig

**Files:**
- Create: `engine/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

`tests/test_config.py`:

```python
from engine.config import SimConfig

def test_defaults():
    c = SimConfig()
    assert c.lookback_5m == 288
    assert c.maker_fee == 0.0022
    assert c.starting_capital == 1000.0
    assert c.price_tick == 0.00001

def test_override():
    c = SimConfig(lookback_5m=100, maker_fee=0.0)
    assert c.lookback_5m == 100
    assert c.maker_fee == 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_config.py -v`
Expected: FAIL (ModuleNotFoundError: engine.config).

- [ ] **Step 3: Write minimal implementation**

`engine/config.py`:

```python
from dataclasses import dataclass


@dataclass
class SimConfig:
    lookback_5m: int = 288          # сколько закрытых 5m видит стратегия (24ч)
    maker_fee: float = 0.0022       # комиссия maker за сторону (round-trip ≈ 0.44%)
    starting_capital: float = 1000.0
    price_tick: float = 0.00001     # шаг цены DOGEUSDT
    qty_step: float = 1.0           # шаг количества
    slippage: float = 0.0           # резерв для market/stop (Спек №3)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_config.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add engine/config.py tests/test_config.py
git commit -m "feat: SimConfig with default hyperparameters

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 3: Order/Fill/Position/Trade data types

**Files:**
- Create: `engine/orders.py`
- Test: `tests/test_orders.py`

- [ ] **Step 1: Write the failing test**

`tests/test_orders.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_orders.py -v`
Expected: FAIL (ModuleNotFoundError: engine.orders).

- [ ] **Step 3: Write minimal implementation**

`engine/orders.py`:

```python
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class Side(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    LIMIT = "limit"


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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_orders.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add engine/orders.py tests/test_orders.py
git commit -m "feat: order/fill/position/trade data types

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 4: Honest fill resolution (strict penetration)

**Files:**
- Create: `engine/state.py` (only `Bar` here; `FormingBar`/`MarketState` added in Task 7)
- Create: `engine/fills.py`
- Test: `tests/test_fills.py`

- [ ] **Step 1: Write the failing test**

`tests/test_fills.py`:

```python
from engine.state import Bar
from engine.orders import Order, Side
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_fills.py -v`
Expected: FAIL (ModuleNotFoundError: engine.state / engine.fills).

- [ ] **Step 3: Write minimal implementation**

`engine/state.py`:

```python
from dataclasses import dataclass


@dataclass
class Bar:
    open_time: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_time: int
```

`engine/fills.py`:

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_fills.py -v`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```bash
git add engine/state.py engine/fills.py tests/test_fills.py
git commit -m "feat: honest limit fill resolution (strict penetration)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 5: Portfolio — open, close, fees, equity

**Files:**
- Create: `engine/portfolio.py`
- Test: `tests/test_portfolio.py`

- [ ] **Step 1: Write the failing test**

`tests/test_portfolio.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_portfolio.py -v`
Expected: FAIL (ModuleNotFoundError: engine.portfolio).

- [ ] **Step 3: Write minimal implementation**

`engine/portfolio.py`:

```python
from engine.orders import Fill, Position, Trade, Side
from engine.state import Bar

_QTY_EPS = 1e-12


def _unrealized(pos: Position, price: float) -> float:
    if pos.side == Side.BUY:
        return (price - pos.entry_price) * pos.qty
    return (pos.entry_price - price) * pos.qty


class Portfolio:
    def __init__(self, starting_capital: float):
        self.cash = starting_capital
        self.positions: list[Position] = []
        self.trades: list[Trade] = []
        self._next_pos_id = 1

    def apply_fill(self, fill: Fill, time: int | None = None) -> None:
        t = fill.time if time is None else time
        self.cash -= fill.fee
        if not fill.reduce_only:
            pos = Position(
                id=self._next_pos_id, side=fill.side, qty=fill.qty,
                entry_price=fill.price, entry_time=t, tag=fill.tag,
                fees_paid=fill.fee, orig_qty=fill.qty,
            )
            self._next_pos_id += 1
            self.positions.append(pos)
            return

        pos = self._find(fill.target_position_id)
        if pos is None:
            return
        close_qty = min(fill.qty, pos.qty)
        sign = 1.0 if pos.side == Side.BUY else -1.0
        pnl = (fill.price - pos.entry_price) * close_qty * sign
        self.cash += pnl
        pos.realized_pnl += pnl
        pos.fees_paid += fill.fee
        pos.qty -= close_qty
        pos.last_exit_price = fill.price
        pos.last_exit_time = t
        if pos.qty <= _QTY_EPS:
            self.trades.append(Trade(
                side=pos.side, qty=pos.orig_qty,
                entry_time=pos.entry_time, entry_price=pos.entry_price,
                exit_time=t, exit_price=fill.price,
                fees=pos.fees_paid, pnl=pos.realized_pnl,
                mae=pos.mae, mfe=pos.mfe,
                entry_tag=pos.tag, exit_tag=fill.tag,
            ))
            self.positions.remove(pos)

    def update_excursions(self, bar: Bar) -> None:
        for pos in self.positions:
            if pos.side == Side.BUY:
                pos.mfe = max(pos.mfe, (bar.high - pos.entry_price) * pos.qty)
                pos.mae = min(pos.mae, (bar.low - pos.entry_price) * pos.qty)
            else:
                pos.mfe = max(pos.mfe, (pos.entry_price - bar.low) * pos.qty)
                pos.mae = min(pos.mae, (pos.entry_price - bar.high) * pos.qty)

    def equity(self, price: float) -> float:
        return self.cash + sum(_unrealized(p, price) for p in self.positions)

    def _find(self, pos_id):
        for p in self.positions:
            if p.id == pos_id:
                return p
        return None
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_portfolio.py -v`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```bash
git add engine/portfolio.py tests/test_portfolio.py
git commit -m "feat: portfolio accounting (open/close/hedge/partial, fees, equity)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 6: FormingBar accumulator + MarketState

**Files:**
- Modify: `engine/state.py` (add `FormingBar`, `MarketState`)
- Test: `tests/test_state.py`

- [ ] **Step 1: Write the failing test**

`tests/test_state.py`:

```python
from engine.state import Bar, FormingBar, MarketState

def _bar(t, o, h, l, c, v):
    return Bar(open_time=t, open=o, high=h, low=l, close=c, volume=v,
               close_time=t + 59_999)

def test_forming_accumulates_volume_and_extremes():
    fb = FormingBar()
    assert fb.has_data is False
    fb.add(_bar(0,      0.10, 0.11, 0.099, 0.105, 100.0))
    fb.add(_bar(60000,  0.105, 0.107, 0.10, 0.101, 50.0))
    bar = fb.to_bar()
    assert bar.open == 0.10           # первая минутка
    assert bar.close == 0.101         # последняя минутка
    assert bar.high == 0.11           # max
    assert bar.low == 0.099           # min
    assert bar.volume == 150.0        # сумма
    assert bar.open_time == 0

def test_forming_reset_clears():
    fb = FormingBar()
    fb.add(_bar(0, 0.10, 0.11, 0.099, 0.105, 100.0))
    fb.reset()
    assert fb.has_data is False

def test_marketstate_holds_fields():
    s = MarketState(now=59_999, price=0.10, closed_5m=[], forming_5m=None,
                    new_5m_closed=False, positions=[], equity=1000.0,
                    cash=1000.0, open_orders=[], fills=[])
    assert s.equity == 1000.0 and s.new_5m_closed is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_state.py -v`
Expected: FAIL (ImportError: cannot import name 'FormingBar').

- [ ] **Step 3: Write minimal implementation**

Append to `engine/state.py`:

```python
from typing import Optional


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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_state.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add engine/state.py tests/test_state.py
git commit -m "feat: forming 5m-bar accumulator and MarketState

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 7: Simulator — market replay (no orders yet)

**Files:**
- Create: `engine/simulator.py`
- Test: `tests/test_simulator_replay.py`

Цель задачи: степпинг по минуткам, накопление формирующегося 5m, закрытие 5m по сетке, скользящее окно `closed_5m`, флаг `new_5m_closed`, `done()`. Ордеров пока нет.

- [ ] **Step 1: Write the failing test**

`tests/test_simulator_replay.py`:

```python
from engine.state import Bar
from engine.config import SimConfig
from engine.simulator import Simulator

def _series(n):
    """n минуток подряд от epoch 0, цена константа 0.10."""
    bars = []
    for i in range(n):
        t = i * 60_000
        bars.append(Bar(open_time=t, open=0.10, high=0.10, low=0.10,
                        close=0.10, volume=1.0, close_time=t + 59_999))
    return bars

def test_step_advances_and_reports_time():
    sim = Simulator(_series(3), SimConfig())
    s0 = sim.step()
    assert s0.now == 59_999 and s0.price == 0.10
    assert sim.done() is False

def test_5m_closes_on_fifth_minute():
    sim = Simulator(_series(6), SimConfig())
    states = [sim.step() for _ in range(6)]
    # минутки с open_time 0,60k,120k,180k,240k -> 5-я (240k) закрывает 5m
    assert states[4].new_5m_closed is True
    assert len(states[4].closed_5m) == 1
    # до этого закрытых нет
    assert all(st.new_5m_closed is False for st in states[:4])
    assert states[4].closed_5m[0].volume == 5.0   # сумма 5 минуток

def test_forming_bar_visible_before_close():
    sim = Simulator(_series(3), SimConfig())
    s0 = sim.step(); s1 = sim.step()
    assert s1.forming_5m is not None
    assert s1.forming_5m.volume == 2.0            # 2 минутки накоплено

def test_window_caps_at_lookback():
    # 11 закрытых 5m = 55 минуток; lookback=3 -> окно держит 3
    sim = Simulator(_series(55), SimConfig(lookback_5m=3))
    last = None
    while not sim.done():
        last = sim.step()
    assert len(last.closed_5m) == 3

def test_done_after_last_bar():
    sim = Simulator(_series(2), SimConfig())
    sim.step(); sim.step()
    assert sim.done() is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_simulator_replay.py -v`
Expected: FAIL (ModuleNotFoundError: engine.simulator).

- [ ] **Step 3: Write minimal implementation**

`engine/simulator.py`:

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_simulator_replay.py -v`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```bash
git add engine/simulator.py tests/test_simulator_replay.py
git commit -m "feat: simulator market replay with 5m aggregation and window

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 8: Simulator — orders, fills, no-lookahead ordering

**Files:**
- Modify: `engine/simulator.py` (add `submit`, order activation, fill wiring)
- Test: `tests/test_simulator_orders.py`

Ключевое правило (no-lookahead): ордер, поданный после `state(m)`, активируется в начале СЛЕДУЮЩЕГО `step()` и может заполниться не раньше следующей минутки.

- [ ] **Step 1: Write the failing test**

`tests/test_simulator_orders.py`:

```python
from engine.state import Bar
from engine.config import SimConfig
from engine.simulator import Simulator
from engine.orders import Order, Side

def _bar(i, o, h, l, c, v=1.0):
    t = i * 60_000
    return Bar(open_time=t, open=o, high=h, low=l, close=c, volume=v,
               close_time=t + 59_999)

def test_order_does_not_fill_on_already_seen_bar():
    # bar0 проникает 0.099 (low 0.095); bar1 НЕ проникает (low 0.10)
    bars = [_bar(0, 0.10, 0.10, 0.095, 0.10), _bar(1, 0.10, 0.10, 0.10, 0.10)]
    sim = Simulator(bars, SimConfig(maker_fee=0.0))
    s0 = sim.step()                                  # увидели bar0
    sim.submit([Order(id=1, side=Side.BUY, price=0.099, qty=100.0)])
    s1 = sim.step()                                  # bar1 не проникает
    assert s1.fills == []                             # не заполнилось задним числом
    assert s1.positions == []

def test_order_fills_on_next_bar_when_penetrated():
    bars = [_bar(0, 0.10, 0.10, 0.10, 0.10), _bar(1, 0.10, 0.10, 0.095, 0.098)]
    sim = Simulator(bars, SimConfig(maker_fee=0.0))
    sim.step()
    sim.submit([Order(id=1, side=Side.BUY, price=0.099, qty=100.0)])
    s1 = sim.step()
    assert len(s1.fills) == 1
    assert len(s1.positions) == 1 and s1.positions[0].side == Side.BUY

def test_round_trip_equity_matches_fee():
    # вход и выход по 0.10, qty 100 -> ноционал 10, RT комиссия 0.0044*10 = 0.044
    bars = [_bar(0, 0.10, 0.10, 0.10, 0.10),
            _bar(1, 0.10, 0.10, 0.098, 0.10),   # buy 0.099 fills (low 0.098 < 0.099)
            _bar(2, 0.10, 0.105, 0.10, 0.10)]   # sell 0.101 fills (high 0.105 > 0.101)
    sim = Simulator(bars, SimConfig(maker_fee=0.0022, starting_capital=1000.0))
    sim.step()
    sim.submit([Order(id=1, side=Side.BUY, price=0.099, qty=100.0)])
    s1 = sim.step()
    pid = s1.positions[0].id
    sim.submit([Order(id=2, side=Side.SELL, price=0.101, qty=100.0,
                      reduce_only=True, target_position_id=pid, tag="exit")])
    s2 = sim.step()
    assert s2.positions == []
    # PnL = (0.101-0.099)*100 = 0.2; комиссии = 0.099*100*0.0022 + 0.101*100*0.0022
    expected_fees = 0.099 * 100 * 0.0022 + 0.101 * 100 * 0.0022
    assert abs(s2.equity - (1000.0 + 0.2 - expected_fees)) < 1e-9

def test_cancel_removes_order():
    bars = [_bar(0, 0.10, 0.10, 0.10, 0.10), _bar(1, 0.10, 0.10, 0.095, 0.10)]
    sim = Simulator(bars, SimConfig(maker_fee=0.0))
    sim.step()
    sim.submit([Order(id=1, side=Side.BUY, price=0.099, qty=100.0)])
    sim.cancel(1)
    s1 = sim.step()
    assert s1.fills == [] and s1.positions == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_simulator_orders.py -v`
Expected: FAIL (AttributeError: 'Simulator' object has no attribute 'submit').

- [ ] **Step 3: Write minimal implementation**

Modify `engine/simulator.py`:

Add import at top:

```python
from engine.fills import resolve_fills
from engine.orders import Order
```

Add to `__init__` (after `self._portfolio = ...`):

```python
        self._open_orders: list[Order] = []
        self._pending: list[Order] = []
        self._cancels: set[int] = set()
```

Add methods:

```python
    def submit(self, orders: list[Order]) -> None:
        """Ордера становятся активны со СЛЕДУЮЩЕГО шага (no-lookahead)."""
        self._pending.extend(orders)

    def cancel(self, order_id: int) -> None:
        self._cancels.add(order_id)
```

Rewrite `step()` so that order activation + fills happen BEFORE building state:

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_simulator_orders.py -v`
Expected: PASS (4 passed). Also re-run replay tests: `python -m pytest tests/test_simulator_replay.py -v` → still PASS.

- [ ] **Step 5: Commit**

```bash
git add engine/simulator.py tests/test_simulator_orders.py
git commit -m "feat: simulator order submission, fills, no-lookahead activation

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 9: Data loader — load 1m, validate, cross-check 5m

**Files:**
- Create: `engine/loader.py`
- Test: `tests/test_loader.py`

- [ ] **Step 1: Write the failing test**

`tests/test_loader.py`:

```python
import pandas as pd
from engine.loader import load_1m, validate_1m, cross_check_5m

def _write_csv(path, rows):
    # rows: list of (open_time, o, h, l, c, v)
    df = pd.DataFrame(rows, columns=["Open time", "Open", "High", "Low",
                                     "Close", "Volume"])
    df["Close Time"] = df["Open time"] + 59_999
    df.to_csv(path, index=False)

def test_load_1m_parses_bars(tmp_path):
    p = tmp_path / "m1.csv"
    _write_csv(p, [(0, 0.10, 0.11, 0.09, 0.105, 100.0),
                   (60000, 0.105, 0.106, 0.10, 0.101, 50.0)])
    bars = load_1m(str(p))
    assert len(bars) == 2
    assert bars[0].open_time == 0 and bars[0].close == 0.105
    assert bars[1].close_time == 60000 + 59_999

def test_validate_detects_gap(tmp_path):
    p = tmp_path / "gap.csv"
    _write_csv(p, [(0, 0.1, 0.1, 0.1, 0.1, 1.0),
                   (120000, 0.1, 0.1, 0.1, 0.1, 1.0)])  # пропущена минутка 60000
    bars = load_1m(str(p))
    report = validate_1m(bars)
    assert report.gaps == [(0, 120000)]
    assert report.duplicates == []

def test_validate_detects_duplicate(tmp_path):
    p = tmp_path / "dup.csv"
    _write_csv(p, [(0, 0.1, 0.1, 0.1, 0.1, 1.0),
                   (0, 0.1, 0.1, 0.1, 0.1, 1.0)])
    report = validate_1m(load_1m(str(p)))
    assert report.duplicates == [0]

def test_cross_check_5m_matches_aggregation(tmp_path):
    m1 = tmp_path / "m1.csv"
    rows = [(i * 60000, 0.10, 0.10 + i * 0.001, 0.09, 0.10 + i * 0.0005, 10.0)
            for i in range(5)]
    _write_csv(m1, rows)
    # эталонный 5m: open первой, close последней, high=max, low=min, vol=сумма
    m5 = tmp_path / "m5.csv"
    pd.DataFrame([[0, 0.10, 0.104, 0.09, 0.102, 50.0, 299_999]],
                 columns=["Open time", "Open", "High", "Low", "Close",
                          "Volume", "Close Time"]).to_csv(m5, index=False)
    bars = load_1m(str(m1))
    mismatches = cross_check_5m(bars, str(m5))
    assert mismatches == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_loader.py -v`
Expected: FAIL (ModuleNotFoundError: engine.loader).

- [ ] **Step 3: Write minimal implementation**

`engine/loader.py`:

```python
from dataclasses import dataclass, field

import pandas as pd

from engine.state import Bar

ONE_MIN_MS = 60_000
FIVE_MIN_MS = 300_000


@dataclass
class GapReport:
    gaps: list = field(default_factory=list)        # [(prev_open_time, next_open_time)]
    duplicates: list = field(default_factory=list)  # [open_time]
    non_monotonic: list = field(default_factory=list)


def load_1m(path: str) -> list[Bar]:
    df = pd.read_csv(path)
    df["Open time"] = df["Open time"].astype("int64")
    if "Close Time" not in df.columns:
        df["Close Time"] = df["Open time"] + ONE_MIN_MS - 1
    bars = [
        Bar(open_time=int(r["Open time"]), open=float(r["Open"]),
            high=float(r["High"]), low=float(r["Low"]), close=float(r["Close"]),
            volume=float(r["Volume"]), close_time=int(r["Close Time"]))
        for _, r in df.iterrows()
    ]
    return bars


def validate_1m(bars: list[Bar]) -> GapReport:
    report = GapReport()
    seen = set()
    for i, b in enumerate(bars):
        if b.open_time in seen:
            report.duplicates.append(b.open_time)
        seen.add(b.open_time)
        if i == 0:
            continue
        prev = bars[i - 1].open_time
        diff = b.open_time - prev
        if diff < 0:
            report.non_monotonic.append(b.open_time)
        elif diff > ONE_MIN_MS:
            report.gaps.append((prev, b.open_time))
    return report


def cross_check_5m(bars_1m: list[Bar], path_5m: str, tol: float = 1e-9) -> list:
    """Сверяет загруженный 5m-файл с агрегацией 1m. Возвращает список расхождений."""
    df = pd.read_csv(path_5m)
    df["Open time"] = df["Open time"].astype("int64")
    buckets: dict[int, list[Bar]] = {}
    for b in bars_1m:
        key = b.open_time - (b.open_time % FIVE_MIN_MS)
        buckets.setdefault(key, []).append(b)

    mismatches = []
    for _, r in df.iterrows():
        key = int(r["Open time"])
        group = buckets.get(key)
        if not group:
            mismatches.append((key, "no_1m_bars"))
            continue
        agg_open = group[0].open
        agg_close = group[-1].close
        agg_high = max(g.high for g in group)
        agg_low = min(g.low for g in group)
        agg_vol = sum(g.volume for g in group)
        if (abs(agg_open - float(r["Open"])) > tol
                or abs(agg_close - float(r["Close"])) > tol
                or abs(agg_high - float(r["High"])) > tol
                or abs(agg_low - float(r["Low"])) > tol
                or abs(agg_vol - float(r["Volume"])) > tol):
            mismatches.append((key, "ohlcv_mismatch"))
    return mismatches
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_loader.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add engine/loader.py tests/test_loader.py
git commit -m "feat: 1m loader with gap validation and 5m cross-check

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 10: End-to-end stub strategy + full suite

**Files:**
- Create: `tests/test_end_to_end.py`
- Create: `examples/run_stub.py`

Цель: доказать DoD — степпинг по серии, заглушка-стратегия торгует через `submit`, эквити детерминирована, весь suite зелёный.

- [ ] **Step 1: Write the failing test**

`tests/test_end_to_end.py`:

```python
from engine.state import Bar
from engine.config import SimConfig
from engine.simulator import Simulator
from engine.orders import Order, Side

def _bar(i, o, h, l, c, v=1.0):
    t = i * 60_000
    return Bar(open_time=t, open=o, high=h, low=l, close=c, volume=v,
               close_time=t + 59_999)

def _run():
    # пилообразная цена: вниз к 0.099 (вход long), вверх к 0.101 (выход)
    bars = [
        _bar(0, 0.100, 0.100, 0.100, 0.100),
        _bar(1, 0.100, 0.100, 0.095, 0.098),   # long 0.099 fills
        _bar(2, 0.100, 0.105, 0.100, 0.102),   # exit 0.101 fills
    ]
    sim = Simulator(bars, SimConfig(maker_fee=0.0022, starting_capital=1000.0))
    pid = None
    equities = []
    while not sim.done():
        s = sim.step()
        equities.append(s.equity)
        if s.new_5m_closed:
            pass
        if not s.positions and pid is None and s.now == 59_999:
            sim.submit([Order(id=1, side=Side.BUY, price=0.099, qty=100.0)])
        if s.positions and pid is None:
            pid = s.positions[0].id
            sim.submit([Order(id=2, side=Side.SELL, price=0.101, qty=100.0,
                              reduce_only=True, target_position_id=pid)])
    return equities, sim

def test_end_to_end_deterministic():
    e1, sim1 = _run()
    e2, sim2 = _run()
    assert e1 == e2                       # детерминизм
    assert len(sim1._portfolio.trades) == 1
    expected_fees = 0.099 * 100 * 0.0022 + 0.101 * 100 * 0.0022
    assert abs(e1[-1] - (1000.0 + 0.2 - expected_fees)) < 1e-9
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_end_to_end.py -v`
Expected: FAIL (если imports/логика ещё не сходятся) — затем доводим до PASS.
Если уже проходит на существующем коде — это валидный исход TDD для интеграционного теста (новой логики не требуется).

- [ ] **Step 3: Write the runnable example**

`examples/run_stub.py`:

```python
"""Пример: прогон движка на загруженном 1m-файле с заглушкой-стратегией.

Запуск: python examples/run_stub.py path/to/DOGEUSDT_1m.csv
"""
import sys

from engine.loader import load_1m, validate_1m
from engine.config import SimConfig
from engine.simulator import Simulator


def main(path: str) -> None:
    bars = load_1m(path)
    report = validate_1m(bars)
    print(f"Загружено 1m-баров: {len(bars)}")
    print(f"Гэпы: {len(report.gaps)}, дубли: {len(report.duplicates)}, "
          f"немонотонность: {len(report.non_monotonic)}")

    sim = Simulator(bars, SimConfig())
    steps = 0
    closed_5m_count = 0
    while not sim.done():
        s = sim.step()
        steps += 1
        if s.new_5m_closed:
            closed_5m_count += 1
    print(f"Шагов (минуток): {steps}, закрытых 5m-баров: {closed_5m_count}")
    print(f"Финальная эквити (без сделок): {s.equity:.4f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python examples/run_stub.py <1m_csv_path>")
        sys.exit(1)
    main(sys.argv[1])
```

- [ ] **Step 4: Run full suite**

Run: `python -m pytest -v`
Expected: ALL PASS (config, orders, fills, portfolio, state, simulator replay, simulator orders, loader, end-to-end, sanity).

- [ ] **Step 5: Commit**

```bash
git add tests/test_end_to_end.py examples/run_stub.py
git commit -m "test: end-to-end deterministic run + stub example

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Definition of Done (проверка против спека)

- [ ] `loader` грузит 1m, валидирует гэпы/дубли, `cross_check_5m` сверяет агрегацию (Task 9).
- [ ] `Simulator.step()` прогоняет историю; эквити детерминирована (Task 10).
- [ ] Заглушка-стратегия проходит end-to-end (Task 10).
- [ ] Тесты §11 спека покрыты: проникновение/касание/гэп лимитки (Task 4), no-lookahead (Task 8), время/окно/forming (Task 7), round-trip 0.44% и PnL/эквити/хедж/частичное закрытие (Task 5, 8), loader-валидация (Task 9).
- [ ] Lookahead невозможен: ордер не заполняется на уже увиденном баре (Task 8), состояние без незакрытого/будущего бара (Task 7).
