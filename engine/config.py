from dataclasses import dataclass

ONE_MIN_MS = 60_000
BARS_PER_DAY_1M = 1440             # 1m-баров в сутках


@dataclass
class SimConfig:
    lookback_5m: int = 288          # сколько закрытых 5m видит стратегия (24ч)
    maker_fee: float = 0.0022       # комиссия maker за сторону (round-trip ≈ 0.44%)
    taker_fee: float = 0.0022       # комиссия taker за сторону (= maker, market не дешевле; пессимизм)
    starting_capital: float = 1000.0
    price_tick: float = 0.00001     # шаг цены DOGEUSDT
    qty_step: float = 1.0           # шаг количества
    slippage: float = 0.0005        # проскальзывание market-ордеров (доля цены); лимитки не трогает


@dataclass
class EpisodeConfig:
    """Нарезка ряда на обучающие эпизоды со случайным стартом (Шаг 5).

    Ряд делится на train/val (валидация отрезается с конца и под обучение НЕ идёт).
    `Simulator.random_episode()` берёт случайную закрывшуюся 5m-свечу из train как
    старт эпизода. Слева от старта остаётся `warmup_bars` истории на прогрев
    индикаторов; последний `last_day_guard`-хвост train под старт запрещён.
    """
    val_frac: float = 0.15                       # доля данных с конца под валидацию
    warmup_bars: int = 3 * BARS_PER_DAY_1M       # 1m-баров прогрева слева от старта (3 дня)
    episode_bars: int = 3 * BARS_PER_DAY_1M      # длина живого эпизода в 1m-барах (3 дня)
    last_day_guard: int = BARS_PER_DAY_1M        # запретный хвост train под старт (1 день)
