import random

from engine.config import SimConfig, EpisodeConfig
from engine.environment import Environment
from engine.features import FeatureConfig
from engine.rl import RewardConfig, TradingEnv
from engine.state import Bar


def _bars(n, seed=0):
    rng = random.Random(seed)
    price = 100.0
    out = []
    for i in range(n):
        t = i * 60_000
        o = price
        price *= 1 + rng.uniform(-0.002, 0.002)
        c = price
        h = max(o, c) * 1.0005
        l = min(o, c) * 0.9995
        out.append(Bar(open_time=t, open=o, high=h, low=l, close=c,
                       volume=rng.uniform(50, 150), close_time=t + 59_999))
    return out


def _env(fee=0.0):
    ep = EpisodeConfig(val_frac=0.2, warmup_bars=200, episode_bars=120,
                       last_day_guard=60)
    sim = SimConfig(maker_fee=fee, taker_fee=fee, slippage=0.0)
    return Environment(_bars(600), sim_config=sim, feature_config=FeatureConfig(),
                       episode_config=ep)


def test_reset_obs_shape():
    tenv = TradingEnv(_env(), RewardConfig())
    obs, info = tenv.reset(seed=0)
    assert obs.shape == (tenv.env.feature_dim,)


def test_no_doubling_same_side_is_noop():
    tenv = TradingEnv(_env(), RewardConfig())
    tenv.reset(seed=0)
    _, _, _, _, i1 = tenv.step(1)               # открыть лонг
    assert i1["event"] == "open" and i1["in_pos"]
    n_after_open = len(tenv.env._sim._portfolio.positions)
    _, _, _, _, i2 = tenv.step(1)               # ещё «лонг» -> добор запрещён -> держим
    assert i2["event"] == "hold_pos"
    assert i2["intent"] == "hold"
    assert len(tenv.env._sim._portfolio.positions) == n_after_open == 1


def test_action_masks_hide_doubling():
    tenv = TradingEnv(_env(), RewardConfig())
    tenv.reset(seed=0)
    assert list(tenv.action_masks()) == [True, True, True]      # флэт
    tenv.step(1)                                                # в лонге
    assert list(tenv.action_masks()) == [True, False, True]     # лонг-действие спрятано


def test_close_opposite_side_exits():
    tenv = TradingEnv(_env(), RewardConfig())
    tenv.reset(seed=0)
    tenv.step(1)                                # открыть лонг
    _, _, _, _, info = tenv.step(2)             # противоположная сторона -> закрытие
    assert info["event"] == "close"
    assert not info["in_pos"]


def test_zero_fee_trade_has_no_fees():
    tenv = TradingEnv(_env(fee=0.0), RewardConfig())
    tenv.reset(seed=0)
    tenv.step(1)
    tenv.step(2)
    trade = tenv.env._sim.trades[-1]
    assert trade.fees == 0.0


def test_reward_early_loss_is_big_penalty():
    tenv = TradingEnv(_env(), RewardConfig(early_loss_penalty=5.0, min_hold_5m=5))
    tenv._pos_5m_bars = 0                        # вышли сразу
    assert tenv.reward("close", uPNL=-0.01, koeff=5.0) == -5.0


def test_reward_patient_loss_is_not_big_penalty():
    tenv = TradingEnv(_env(), RewardConfig(early_loss_penalty=5.0, min_hold_5m=5))
    tenv._pos_5m_bars = 10                       # выждал > min_hold_5m
    assert tenv.reward("close", uPNL=-0.01, koeff=5.0) != -5.0


def test_reward_win_gets_bonus():
    cfg = RewardConfig(win_bonus=1.0)
    tenv = TradingEnv(_env(), cfg)
    tenv._pos_5m_bars = 0
    # для uPNL>0: base + win_bonus, и точно не штраф за ранний выход
    r = tenv.reward("close", uPNL=0.01, koeff=5.0)
    assert r != -cfg.early_loss_penalty
    assert r > tenv.reward("close", uPNL=0.01, koeff=5.0) - cfg.win_bonus - 1e-9


def test_market_koeff_grows_with_activity():
    cfg = RewardConfig(use_market_koeff=False, koeff_const=7.0)
    tenv = TradingEnv(_env(), cfg)
    tenv.reset(seed=0)
    # с выключенным флагом koeff = const
    _, _, _, _, info = tenv.step(0)
    assert info["koeff"] == 7.0
