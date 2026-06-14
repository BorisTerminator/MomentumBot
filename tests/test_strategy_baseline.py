"""Детерминированные сценарии baseline-стратегии (Спек №4, §9).

Гоняем Simulator + BaselineStrategy через руками заданные 1m-бары и фейковый
LevelView с одним сильным уровнем-сопротивлением на 101 (база цены 100, ATR=1.0
из разминки). Малые дистанции в тест-конфиге, чтобы сценарии были компактны.
"""
from engine.state import Bar
from engine.config import SimConfig
from engine.simulator import Simulator
from engine.levels.types import HLevel, LevelView
from engine.strategy import BaselineStrategy, StrategyConfig

LEVEL = 101.0

TCFG = StrategyConfig(
    target_atr=1.0, stop_atr=0.5, break_atr=0.5, breakout_target_atr=1.0,
    break_stop_atr=0.5, trail_atr=0.5, mom_lookback=1, breakeven_frac=0.5,
    be_buffer_atr=0.1, prox_atr=1.0, arm_window=4, re_enter_atr=0.25,
)
SCFG = SimConfig(maker_fee=0.0, taker_fee=0.0, slippage=0.0)


def _bars(seq, warm_n=16):
    """Разминка (ATR=1.0, цена 100) + сценарные 1m-бары (o,h,l,c)."""
    out, i = [], 0
    for _ in range(warm_n * 5):
        t = i * 60_000
        out.append(Bar(t, 100, 100.5, 99.5, 100, 1.0, t + 59_999)); i += 1
    for (o, h, l, c) in seq:
        t = i * 60_000
        out.append(Bar(t, o, h, l, c, 1.0, t + 59_999)); i += 1
    return out


def _drive(seq, level=LEVEL, cfg=TCFG, scfg=SCFG, strength=1.0):
    sim = Simulator(_bars(seq), scfg)
    strat = BaselineStrategy(cfg)
    max_pos = 0
    while not sim.done():
        state = sim.step()
        view = LevelView(
            levels=[HLevel(price=level, strength=strength, touches=3,
                           last_touch=state.now, created_at=0)],
            channel=None, price=state.price, main_frac=0.6)
        d = strat.decide(state, view)
        sim.submit(d.submit)
        for cid in d.cancel:
            sim.cancel(cid)
        max_pos = max(max_pos, len(state.positions))
    return sim.trades, max_pos


# --- исход 2: отскок доезжает до цели -> прибыль ---

def test_bounce_win():
    seq = [
        (100, 101.2, 100, 101),     # вход: sell-limit@101 налился -> шорт@101
        (101, 101, 99.7, 100),      # упали: target buy-limit@100 налился -> прибыль
        (100, 100.1, 99.9, 100),
    ]
    trades, max_pos = _drive(seq)
    assert len(trades) == 1
    assert trades[0].pnl > 0
    assert max_pos <= 1


# --- исход 2.1: цена не дошла до уровня -> сделки нет ---

def test_not_reached_no_trade():
    seq = [(100, 100.8, 99.5, 100) for _ in range(10)]   # хай 100.8 < 101, лимитка не льётся
    trades, max_pos = _drive(seq)
    assert len(trades) == 0
    assert max_pos == 0


# --- исход 1: чистый пробой -> отскок выбит, разворот по тренду доезжает ---

def test_clean_breakout_two_trades():
    seq = [
        (100, 101.2, 100, 101),      # вход шорт@101
        (101, 101.7, 101, 101.6),    # стоп сквозь уровень (close 101.6 > 101.5) -> ARMED вверх
        (101.6, 101.6, 101.5, 101.6),  # шорт закрывается по market@open
        (101.6, 101.8, 101.6, 101.7),
        (101.7, 102.0, 101.7, 102.0),  # 5m-закрытие 102 > порога -> подтверждение -> market BUY
        (102.0, 102.0, 101.9, 102.0),  # breakout long налился@open
        (102, 103.4, 102, 103.3),    # доезжаем до далёкой цели -> прибыль
        (103, 103.1, 102.9, 103),
    ]
    trades, max_pos = _drive(seq)
    assert len(trades) == 2
    assert trades[0].pnl < 0          # отскок-шорт выбит в минус
    assert trades[1].pnl > 0          # разворот-лонг в плюс
    assert max_pos <= 1


# --- исход 1.1a: ложный пробой без подтверждения -> один минус по отскоку ---

def test_false_break_no_confirm_one_trade():
    seq = [
        (100, 101.2, 100, 101),      # вход шорт@101
        (101, 101.7, 101, 101.6),    # стоп сквозь уровень -> ARMED вверх
        (101.6, 101.6, 101.5, 101.6),  # шорт закрывается@open
        (101.6, 101.6, 100.3, 100.4),  # цена вернулась внутрь (<100.73) -> ложный пробой -> cooldown
        (100.4, 100.5, 100.3, 100.4),
    ]
    trades, max_pos = _drive(seq)
    assert len(trades) == 1
    assert trades[0].pnl < 0
    assert max_pos <= 1


# --- исход 1.1b: ложный пробой с подтверждением -> два минуса ---

def test_false_break_with_confirm_two_losses():
    seq = [
        (100, 101.2, 100, 101),       # вход шорт@101
        (101, 101.7, 101, 101.6),     # стоп -> ARMED вверх
        (101.6, 101.6, 101.5, 101.6),   # шорт закрывается@open
        (101.6, 101.8, 101.6, 101.7),
        (101.7, 102.0, 101.7, 102.0),   # подтверждение -> market BUY
        (102.0, 102.0, 101.9, 102.0),   # breakout long@open=102
        (102, 102, 100.9, 101.0),     # развернулось вниз -> трейлинг/стоп
        (101, 101, 100.6, 100.7),     # лонг закрывается@open в минус
        (100.7, 100.8, 100.6, 100.7),
    ]
    trades, max_pos = _drive(seq)
    assert len(trades) == 2
    assert trades[0].pnl < 0
    assert trades[1].pnl < 0
    assert max_pos <= 1


# --- безубыток: прошли полпути, вернулись к входу -> выход ≈ в ноль, не полный стоп ---

def test_breakeven_protects():
    seq = [
        (100, 101.2, 100, 101),       # вход шорт@101
        (101, 101, 100.3, 100.4),     # favor=0.6>=0.5 -> безубыток, стоп -> 100.9
        (100.4, 101.0, 100.4, 101.0),   # вернулись к 101 -> стоп по безубытку
        (101, 101, 100.6, 100.7),     # закрытие@open≈101 -> pnl≈0
        (100.7, 100.8, 100.6, 100.7),
    ]
    trades, max_pos = _drive(seq)
    assert len(trades) == 1
    assert trades[0].pnl > -1.0       # НЕ полный стоп (-stop_atr*qty≈-5), а ≈безубыток
    assert max_pos <= 1
