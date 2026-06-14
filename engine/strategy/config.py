from dataclasses import dataclass
from typing import Optional


@dataclass
class StrategyConfig:
    """Гиперпараметры baseline-стратегии «Отскок с разворотом по пробою» (Спек №4, §7)."""

    # --- общее ---
    atr_period: int = 14                  # период ATR (согласован с уровнями/признаками)
    main_frac: Optional[float] = None     # планка «сильного» уровня; None -> взять view.main_frac
    mom_lookback: int = 3                 # горизонт моментума (в 5m-барах) для знака тренда

    # --- вход на отскок ---
    prox_atr: float = 1.0                 # зона у уровня для входа (в ATR)
    entry_offset_atr: float = 0.0         # сдвиг лимитки входа от линии уровня (0 = на линии)

    # --- управление отскоком ---
    target_atr: float = 1.2               # скромная фикс. цель отскока (в ATR)
    stop_atr: float = 0.75                # стоп отскока за уровнем (в ATR)
    breakeven_frac: float = 0.5           # доля пути до цели, после которой стоп -> безубыток
    be_buffer_atr: float = 0.1            # буфер безубытка (на комиссии), в ATR

    # --- подтверждение пробоя и разворот ---
    break_atr: float = 1.0                # порог подтверждённого пробоя за уровнем (закрытая 5m)
    arm_window: int = 3                   # сколько 5m-баров ждём подтверждения
    re_enter_atr: float = 0.25            # возврат внутрь = ложный пробой (в ATR)
    breakout_target_atr: float = 3.0      # мин. цель пробоя (в ATR); берём дальше из неё и след. уровня
    break_stop_atr: float = 0.75          # стоп пробоя обратно за уровень (в ATR)
    trail_atr: float = 1.0                # дистанция трейлинга в пробое (в ATR)

    # --- «не зависать» / cooldown (оба опциональны) ---
    enable_time_stop: bool = False        # принудительный выход по времени
    max_bars_in_trade: int = 24           # time-stop позиции (5m-бары); только при enable_time_stop
    cooldown_enabled: bool = False        # пауза после сделки на уровне
    exit_zone_atr: float = 1.5            # (при cooldown) насколько уйти от уровня, чтобы выйти из паузы

    # --- сайзинг ---
    position_notional_frac: float = 1.0   # размер позиции = доля equity (фикс. размер)
    qty_step: float = 1.0                 # шаг количества (округляем вниз)
