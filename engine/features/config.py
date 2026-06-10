from dataclasses import dataclass


@dataclass
class FeatureConfig:
    """Гиперпараметры извлечения признаков (Спек №3, §8)."""
    atr_period: int = 14                    # период ATR-знаменателя
    rsi_period: int = 14                    # период RSI
    ema_fast: int = 12                      # быстрая EMA для slope
    ema_slow: int = 26                      # медленная EMA для slope
    ret_horizons: tuple = (1, 2, 6)         # горизонты доходностей (в 5m-барах)
    vol_sma_period: int = 20                # средний объём для rvol
    vol_sma_short: int = 5                  # короткое окно тренда объёма
    vol_sma_long: int = 20                  # длинное окно тренда объёма
    atr_sma_period: int = 50               # окно истории ATR для atr_expand
    dist_clamp_atr: float = 5.0             # потолок дистанций до уровней (Блок E)
    ret_clamp_atr: float = 5.0              # потолок доходностей
    prox_scale_atr: float = 3.0             # масштаб lvl_prox (старый Блок D, удаляется в Task 3)
    rvol_clamp: float = 5.0                 # потолок относительного объёма
    wall_dist_clamp_pct: float = 0.05       # потолок относит. дистанции до ближайшей стены
    reach_clamp_pct: float = 0.15           # потолок охвата до дальней стены
    echo_clamp: float = 2.0                 # потолок суммарного эха стороны
    corridor_clamp: float = 1.5             # потолок corridor_pos (пробой за стену)
    corridor_atr_k: float = 5.0             # масштаб ATR-fallback для corridor_pos
    upnl_clamp_atr: float = 10.0           # потолок uPnL
    pos_bars_cap: int = 288                 # потолок длительности позиции (1 день)
    include_exposure: bool = False          # включать F4 pos_exposure (см. §4.1)
    exposure_clamp: float = 2.0             # потолок загрузки счёта (при include_exposure)
    stack_n: int = 1                        # глубина истории (frame-stacking)
