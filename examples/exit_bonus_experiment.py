"""ЭКСПЕРИМЕНТ (курсовая): помогает ли явный exit_bonus агенту фиксировать прибыль?

Сравнивает baseline (exit_bonus=0) vs experiment (exit_bonus>0) при идентичном всём
остальном (тот же setup, что train_rl.ipynb, тот же seed). Меряем ПОВЕДЕНИЕ выхода
(доля сделок, закрытых АГЕНТОМ vs авто-стопом; ср. длительность; как закрыты ПРИБЫЛЬНЫЕ)
и net PnL на отложенном val-хвосте (без lookahead).

Гипотеза юзера: бонус за профитный выход научит закрывать прибыль.
Ожидание (по разбору награды): закрывать будет чаще/раньше, но в плюс не выйдет —
выходного эджа на 5m нет.

Запуск:  TS=100000 python examples/exit_bonus_experiment.py   (TS=2000 для смоука)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))

from sb3_contrib import MaskablePPO                       # noqa: E402
from sb3_contrib.common.wrappers import ActionMasker      # noqa: E402

from engine.loader import load_1m                          # noqa: E402
from engine.config import SimConfig, EpisodeConfig         # noqa: E402
from engine.levels.config import LevelConfig               # noqa: E402
from engine.features import FeatureConfig                  # noqa: E402
from engine.environment import Environment                 # noqa: E402
from engine.rl import RewardConfig, TradingEnv             # noqa: E402
from engine.strategy.report import summarize               # noqa: E402

TIMESTEPS = int(os.environ.get("TS", "100000"))
SEED = 0
VAL_DAYS = 14

DATA = str(root / "Data" / "DOGEUSDT_bybit_1m_2025-01-01_2026-06-04.csv")
bars = load_1m(DATA)

sim_cfg = SimConfig(maker_fee=0.0002, taker_fee=0.0002, slippage=0.0001,
                    starting_capital=1000.0)
level_cfg = LevelConfig()
feature_cfg = FeatureConfig(stack_n=5)
episode_cfg = EpisodeConfig(val_frac=0.15, warmup_bars=1440, episode_bars=2 * 1440,
                            last_day_guard=1440)

# база награды — как в train_rl.ipynb (exit_bonus добавляем сверху)
BASE_REWARD = dict(reward_scale=10.0, per_trade_episode=True, stop_atr_mult=2.5,
                   w_dense=0.15, lam_gain=1.5, lam_loss=0.7, trade_penalty=0.3,
                   min_hold_bars=30, giveback_penalty=0.5, giveback_deadband=0.3)


def make_env(reward_cfg):
    base = Environment(bars, sim_config=sim_cfg, level_config=level_cfg,
                       feature_config=feature_cfg, episode_config=episode_cfg)
    return ActionMasker(TradingEnv(base, reward_cfg), lambda e: e.action_masks())


def train(reward_cfg, seed):
    model = MaskablePPO("MlpPolicy", make_env(reward_cfg), n_steps=2048, batch_size=256,
                        gamma=0.999, learning_rate=3e-4, ent_coef=0.02, verbose=0, seed=seed)
    model.learn(total_timesteps=TIMESTEPS, progress_bar=False)
    return model


def evaluate(model, reward_cfg):
    n_train = len(bars) - int(len(bars) * episode_cfg.val_frac)
    val_bars = bars[n_train:n_train + VAL_DAYS * 1440]
    venv = Environment(val_bars, sim_config=sim_cfg, level_config=level_cfg,
                       feature_config=feature_cfg, episode_config=episode_cfg)
    tenv = TradingEnv(venv, reward_cfg)
    obs, _ = tenv.reset(options={"mode": "sequential"})
    done = False
    while not done:
        mask = tenv.action_masks()
        a, _ = model.predict(obs, action_masks=mask, deterministic=True)
        obs, _, term, trunc, _ = tenv.step(int(a))
        done = term or trunc
    return venv._sim.trades


def metrics(trades):
    if not trades:
        return dict(n=0, net=0, win=0, dd=0, agent_pct=0, hold=0, prof_n=0, prof_agent=0)
    n = len(trades)
    stop = sum(1 for t in trades if t.exit_tag == "stop")
    holds = [(t.exit_time - t.entry_time) / 60000 for t in trades]
    s = summarize(trades)
    prof = [t for t in trades if (t.pnl - t.fees) > 0]
    prof_agent = sum(1 for t in prof if t.exit_tag != "stop")
    return dict(n=n, net=s["net_pct_sum"], win=s["win_rate"], dd=s["max_dd"],
                agent_pct=(n - stop) / n * 100, hold=float(np.mean(holds)),
                prof_n=len(prof),
                prof_agent=(prof_agent / len(prof) * 100 if prof else 0.0))


def main():
    print(f"ЭКСПЕРИМЕНТ exit_bonus | timesteps={TIMESTEPS} seed={SEED} val={VAL_DAYS}д")
    res = {}
    for name, eb in [("baseline", 0.0), ("exit_bonus", 1.0)]:
        print(f"\n[{name}] exit_bonus={eb} — обучение...")
        cfg = RewardConfig(exit_bonus=eb, **BASE_REWARD)
        model = train(cfg, SEED)
        res[name] = metrics(evaluate(model, cfg))
        print(f"  {res[name]}")

    b, e = res["baseline"], res["exit_bonus"]
    print("\n" + "=" * 70)
    print(f"{'метрика':<30}{'baseline':>14}{'exit_bonus':>14}")
    print("-" * 70)
    for k, lbl in [("n", "сделок"), ("agent_pct", "закрыто агентом, %"),
                   ("hold", "ср. холд, мин"), ("prof_agent", "профит закрыт агентом, %"),
                   ("net", "net, %"), ("win", "винрейт, %"), ("dd", "max DD, %")]:
        print(f"{lbl:<30}{b.get(k, 0):>14.2f}{e.get(k, 0):>14.2f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
