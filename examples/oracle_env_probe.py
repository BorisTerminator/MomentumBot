"""oracle_env_probe — диагностика СРЕДЫ через признак-оракул (заглядывание вперёд).

Вопрос: «среда сломана или эджа правда нет?» Ответ ищем экспериментом, где ответ
известен ЗАРАНЕЕ — даём политике подсмотреть будущее.

  • Тест A — ЖАДНАЯ политика по оракулу (без обучения). Проверяет ПРОВОДКУ/УЧЁТ среды:
    если среда честна, политика «знаю будущее» обязана сделать БОЛЬШУЮ прибыль при тех же
    костах. Если нет — дефект в исполнении/награде/учёте, и весь вывод под вопросом.

  • Тест B — учим PPO на оракул-фиче (тот же реальный reward_cfg, что в train_rl.ipynb).
    Проверяет, что САМ механизм обучения (PPO + награда + маска + эпизоды) СПОСОБЕН выжать
    доступный сигнал. Если A в плюс, а B нет → сломан не рынок, а обучение.

ВАЖНО (честность для курсовой): оракул — это КОСТЫЛЬ-ПОДСКАЗКА, он подглядывает в будущее.
На валидации он ТОЖЕ подглядывает — поэтому прибыль здесь доказывает корректность ИЗМЕРИТЕЛЯ,
а не наличие реального эджа. Это нарочно.

Запуск (из-за затенения пакета examples — только через -m):
    python -m examples.oracle_env_probe a       # только тест A (быстро)
    python -m examples.oracle_env_probe both    # A, затем B (минуты на обучение)
"""
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

import numpy as np

from engine.loader import load_1m
from engine.config import SimConfig, EpisodeConfig
from engine.levels.config import LevelConfig
from engine.features import FeatureConfig
from engine.environment import Environment
from engine.rl import RewardConfig, TradingEnv
from engine.strategy.report import summarize

# --- конфиги движка: 1:1 как в train_rl.ipynb (косты ~0.06% RT, уровень MEXC) ---
DATA = str(root / "Data" / "DOGEUSDT_bybit_1m_2025-01-01_2026-06-04.csv")
SIM = SimConfig(maker_fee=0.0002, taker_fee=0.0002, slippage=0.0001, starting_capital=1000.0)
LEVEL = LevelConfig()
FEAT = FeatureConfig(stack_n=5)
EPI = EpisodeConfig(val_frac=0.15, warmup_bars=1 * 1440,
                    episode_bars=2 * 1440, last_day_guard=1440)

# --- параметры оракула ---
ORACLE_N = 60        # на сколько 1m-баров вперёд смотрит оракул (60 мин)
ORACLE_THR = 0.002   # порог входа: торгуем, только если будущий ход > 0.2% (перебить кост)
ORACLE_SCALE = 0.005  # масштаб оракул-фичи для B: ход 0.5% -> 1.0
VAL_DAYS = 21        # длина отрезка валидации

# Награда для теста A — чистый Δequity без штрафов/стопа: оракул сам рулит входами/выходами.
REWARD_A = RewardConfig(reward_scale=10.0, per_trade_episode=False, stop_atr_mult=0.0,
                        w_dense=1.0, lam_gain=0.0, lam_loss=0.0, trade_penalty=0.0,
                        min_hold_bars=0, giveback_penalty=0.0)

# Награда для теста B — РЕАЛЬНАЯ, как в train_rl.ipynb (проверяем фактический конвейер).
REWARD_B = RewardConfig(reward_scale=10.0, per_trade_episode=True, stop_atr_mult=2.5,
                        w_dense=0.15, lam_gain=1.5, lam_loss=0.7, trade_penalty=0.3,
                        min_hold_bars=30, giveback_penalty=0.5, giveback_deadband=0.3)


def future_return(bars, cursor_i, n):
    """Будущая доходность за n 1m-баров от ТЕКУЩЕГО бара (cursor_i-1). Lookahead — намеренно."""
    j = cursor_i - 1
    k = j + n
    if j < 0 or k >= len(bars):
        return 0.0
    c0 = bars[j].close
    return (bars[k].close - c0) / c0 if c0 > 0 else 0.0


def _decide(tenv, desired):
    """Жадное действие: следовать знаку оракула (целевая-сторонняя модель действий)."""
    if not tenv._in_position:
        return 1 if desired > 0 else (2 if desired < 0 else 0)
    if tenv._side > 0:                       # в лонге: держим если вверх, иначе закрыть (tap 2)
        return 0 if desired > 0 else 2
    return 0 if desired < 0 else 1           # в шорте: держим если вниз, иначе закрыть (tap 1)


def _report(tag, trades, final_eq, val_bars):
    s = summarize(trades)
    bh = (val_bars[-1].close / val_bars[0].close - 1.0) * 100.0
    print(f"\n=== {tag} ===")
    if s["n"]:
        print(f"  сделок: {s['n']} | винрейт: {s['win_rate']:.1f}% | "
              f"net: {s['net_pct_sum']:+.2f}% | max DD: {s['max_dd']:.2f}")
    else:
        print("  ни одной сделки")
    print(f"  итоговый equity: {final_eq:,.2f} (старт 1000) | buy&hold за отрезок: {bh:+.2f}%")


def test_a(val_bars):
    """Жадная политика по оракулу через TradingEnv. Проверка проводки/учёта среды."""
    env = Environment(val_bars, SIM, LEVEL, FEAT, EPI)
    tenv = TradingEnv(env, REWARD_A)
    tenv.reset(options={"mode": "sequential"})
    done = False
    while not done:
        fut = future_return(val_bars, env.step_index, ORACLE_N)
        desired = 1 if fut > ORACLE_THR else (-1 if fut < -ORACLE_THR else 0)
        action = _decide(tenv, desired)
        mask = tenv.action_masks()
        if not mask[action]:
            action = 0
        _, _, term, trunc, _ = tenv.step(action)
        done = term or trunc
    _report("ТЕСТ A — жадный оракул (без обучения)", env._sim.trades, env.equity, val_bars)
    return summarize(env._sim.trades)


# ----------------------------------------------------------------- ТЕСТ B (PPO)

def _build_oracle_wrapper():
    import gymnasium as gym

    class OracleObs(gym.ObservationWrapper):
        """Добавляет к наблюдению одну фичу-оракул = клампнутая будущая доходность."""
        def __init__(self, env, bars, n, scale):
            super().__init__(env)
            self._bars, self._n, self._scale = bars, n, scale
            low = np.concatenate([env.observation_space.low, [-np.inf]]).astype(np.float32)
            high = np.concatenate([env.observation_space.high, [np.inf]]).astype(np.float32)
            self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

        def observation(self, observation):
            i = self.env.env.step_index            # курсор симулятора (Environment.step_index)
            fut = future_return(self._bars, i, self._n)
            val = float(np.clip(fut / self._scale, -3.0, 3.0))
            return np.concatenate([observation, [val]]).astype(np.float32)

        def action_masks(self):                    # gymnasium больше не пробрасывает атрибуты
            return self.env.action_masks()

    return OracleObs


def test_b(bars, val_bars, total_timesteps=120_000):
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.wrappers import ActionMasker

    OracleObs = _build_oracle_wrapper()

    def make_env():
        base = Environment(bars, SIM, LEVEL, FEAT, EPI)
        tenv = TradingEnv(base, REWARD_B)
        wrapped = OracleObs(tenv, bars, ORACLE_N, ORACLE_SCALE)
        return ActionMasker(wrapped, lambda e: e.action_masks())

    print(f"\nТЕСТ B: учим PPO на оракул-фиче, {total_timesteps:,} шагов "
          f"(реальный reward_cfg из train_rl.ipynb)…")
    train_env = make_env()
    print("  obs_dim с оракулом:", train_env.observation_space.shape)
    model = MaskablePPO("MlpPolicy", train_env, n_steps=2048, batch_size=256,
                        gamma=0.999, learning_rate=3e-4, ent_coef=0.02, verbose=0, seed=0)
    model.learn(total_timesteps=total_timesteps, progress_bar=True)

    # детерминированная валидация — оракул ТОЖЕ присутствует (тоже подглядывает)
    env = Environment(val_bars, SIM, LEVEL, FEAT, EPI)
    tenv = TradingEnv(env, REWARD_B)
    wrapped = OracleObs(tenv, val_bars, ORACLE_N, ORACLE_SCALE)
    obs, _ = wrapped.reset(options={"mode": "sequential"})
    done = False
    while not done:
        mask = tenv.action_masks()
        action, _ = model.predict(obs, action_masks=mask, deterministic=True)
        obs, _, term, trunc, _ = wrapped.step(int(action))
        done = term or trunc
    _report("ТЕСТ B — PPO, обученный на оракуле (валидация)", env._sim.trades, env.equity, val_bars)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "a"
    bars = load_1m(DATA)
    n_train = len(bars) - int(len(bars) * EPI.val_frac)
    val_bars = bars[n_train:n_train + VAL_DAYS * 1440]
    print(f"загружено 1m-баров: {len(bars):,} | валидация: {len(val_bars):,} "
          f"({VAL_DAYS} дней) | оракул: +{ORACLE_N} мин, порог {ORACLE_THR:.3%}")

    sa = test_a(val_bars)
    if mode in ("both", "b"):
        if sa["n"] and sa["net_pct_sum"] > 0:
            test_b(bars, val_bars)
        else:
            print("\n[стоп] Тест A не дал прибыли — среда не платит даже за идеальный сигнал. "
                  "B запускать бессмысленно: сначала чинить проводку/учёт.")


if __name__ == "__main__":
    main()
