from dataclasses import dataclass


@dataclass
class SimConfig:
    lookback_5m: int = 288          # сколько закрытых 5m видит стратегия (24ч)
    maker_fee: float = 0.0022       # комиссия maker за сторону (round-trip ≈ 0.44%)
    starting_capital: float = 1000.0
    price_tick: float = 0.00001     # шаг цены DOGEUSDT
    qty_step: float = 1.0           # шаг количества
    slippage: float = 0.0           # резерв для market/stop (Спек №3)
