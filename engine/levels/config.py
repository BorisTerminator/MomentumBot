from dataclasses import dataclass, field


@dataclass
class LevelConfig:
    swing_n: int = 3                       # баров слева/справа для свинга
    atr_period: int = 14
    swing_atr_mult: float = 0.5            # мин. проминентность свинга в ATR
    tol_atr_mult: float = 0.5             # полоса касания tol = k*ATR
    min_touches: int = 3                   # мин. касаний на границу
    ladder_days: list = field(default_factory=lambda: [1, 2, 3, 7, 14, 30])
    buffer_days: int = 30
    flat_slope_atr: float = 0.05           # порог "плоско" (ATR/бар)
    require_containment: bool = True
    break_vol_mult: float = 1.5
    vol_sma_period: int = 20
    break_confirm_bars: int = 5
    break_require_volume: bool = True
    break_require_persistence: bool = True
    retired_ttl_bars: int = 288            # срок жизни отставного уровня (1 день)
    bars_per_day: int = 288                # 5m-баров в дне
