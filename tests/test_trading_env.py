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


def test_reward_is_scaled_equity_delta():
    tenv = TradingEnv(_env(), RewardConfig(reward_scale=100.0))
    tenv._start_capital = 1000.0
    tenv._prev_equity = 1000.0
    assert tenv._reward(1010.0) == 1.0          # +1% капитала
    assert tenv._prev_equity == 1010.0          # prev обновился
    assert tenv._reward(1005.0) == -0.5         # просадка -0.5%


def test_flat_step_reward_is_zero():
    tenv = TradingEnv(_env(), RewardConfig())
    tenv.reset(seed=0)
    _, r, _, _, info = tenv.step(0)             # флэт: equity не меняется -> 0
    assert info["event"] == "hold_flat"
    assert r == 0.0


def test_per_trade_episode_terminates_on_close():
    tenv = TradingEnv(_env(fee=0.0), RewardConfig(per_trade_episode=True, stop_atr_mult=0))
    tenv.reset(seed=0)
    _, _, term, _, _ = tenv.step(1)             # открыли
    assert term is False
    _, _, term, _, info = tenv.step(2)          # закрыли -> терминал per-trade
    assert info["event"] == "close"
    assert term is True


def test_stop_order_placed_on_long_open():
    tenv = TradingEnv(_env(fee=0.0), RewardConfig(stop_atr_mult=1.5))
    tenv.reset(seed=0)
    tenv.step(1)                                # открыли лонг
    assert tenv._stop_oid is not None
    assert tenv._stop_price < tenv._entry_price  # стоп лонга ниже входа
    # стоп подан как reduce-only STOP-ордер (в pending или активных)
    pending = tenv.env._sim._pending + tenv.env._sim._open_orders
    stops = [o for o in pending if o.tag == "stop"]
    assert len(stops) == 1 and stops[0].reduce_only


def test_chunk_continues_same_env_without_rewarmup():
    tenv = TradingEnv(_env(fee=0.0), RewardConfig(per_trade_episode=True, stop_atr_mult=0))
    tenv.reset(seed=0)
    env_obj = tenv.env
    tenv.step(1)
    _, _, term, _, _ = tenv.step(2)             # одна сделка -> терминал
    assert term is True
    idx_before = tenv.env.step_index
    tenv.reset(seed=0)                           # должен ПРОДОЛЖИТЬ чанк
    assert tenv.env is env_obj                   # движок не пересоздан
    assert tenv.env.step_index == idx_before     # без отката на прогрев


def test_info_reports_trade_count():
    tenv = TradingEnv(_env(fee=0.0), RewardConfig())
    tenv.reset(seed=0)
    tenv.step(1)                                # открыли
    _, _, _, _, info = tenv.step(2)             # закрыли -> 1 завершённая сделка
    assert info["n_trades"] == 1


# --- Task 1: выпуклая R-награда (форма) ---
from engine.rl.trading_env import convex_reward


def test_convex_reward_is_convex_on_gains():
    # f(2) должно быть БОЛЬШЕ, чем 2*f(1): крупная сделка ценнее двух мелких
    f1 = convex_reward(1.0, 0.5, 0.7, -2.0, 6.0)
    f2 = convex_reward(2.0, 0.5, 0.7, -2.0, 6.0)
    assert f1 == 1.5                 # 1 + 0.5*1*1
    assert f2 == 4.0                 # 2 + 0.5*1*4
    assert f2 > 2 * f1               # выпуклость


def test_convex_reward_loss_aversion():
    # убыток амплифицируется сильнее симметричной прибыли (lam_loss > lam_gain)
    gain = convex_reward(1.0, 0.5, 0.7, -2.0, 6.0)
    loss = convex_reward(-1.0, 0.5, 0.7, -2.0, 6.0)
    assert loss == -1.7              # -1 + 0.7*(-1)*1
    assert abs(loss) > gain


def test_convex_reward_clamps_R():
    # R за пределами клампа обрезается до границ ДО возведения в квадрат
    assert convex_reward(10.0, 0.5, 0.7, -2.0, 6.0) == convex_reward(6.0, 0.5, 0.7, -2.0, 6.0)
    assert convex_reward(-5.0, 0.5, 0.7, -2.0, 6.0) == convex_reward(-2.0, 0.5, 0.7, -2.0, 6.0)


def test_reward_config_has_new_fields():
    cfg = RewardConfig()
    assert cfg.w_dense == 0.15
    assert cfg.lam_gain == 0.5
    assert cfg.lam_loss == 0.7
    assert cfg.r_clamp_lo == -2.0
    assert cfg.r_clamp_hi == 6.0


# --- Task 2: захват риска + терминальная R-награда ---

def test_risk_captured_from_stop_on_open():
    tenv = TradingEnv(_env(fee=0.0), RewardConfig(stop_atr_mult=1.5))
    tenv.reset(seed=0)
    tenv.step(1)                                 # открыли лонг
    pos = tenv._last_state.positions[0]
    expected = abs(tenv._entry_price - tenv._stop_price) * pos.qty
    assert tenv._risk_dollars == expected
    assert tenv._risk_dollars > 0


def test_terminal_reward_paid_once_on_close():
    # на открытии/удержании reward_close не платится; на закрытии — выпуклая R-награда
    tenv = TradingEnv(_env(fee=0.0), RewardConfig(stop_atr_mult=1.5, w_dense=0.0))
    tenv.reset(seed=0)
    _, r_open, _, _, i_open = tenv.step(1)       # открыли (w_dense=0 → dense=0)
    assert i_open["R"] is None
    assert r_open == 0.0
    _, r_close, _, _, i_close = tenv.step(2)     # закрыли
    assert i_close["event"] == "close"
    assert i_close["R"] is not None
    # награда закрытия = reward_scale * convex_reward(R)
    R = i_close["R"]
    expected = tenv.cfg.reward_scale * convex_reward(
        R, tenv.cfg.lam_gain, tenv.cfg.lam_loss, tenv.cfg.r_clamp_lo, tenv.cfg.r_clamp_hi)
    assert abs(r_close - expected) < 1e-6


def test_hybrid_step_has_dense_plus_terminal():
    # на НЕ-закрывающем шаге награда = только dense-часть (w_dense * scaled Δequity)
    tenv = TradingEnv(_env(fee=0.0), RewardConfig(stop_atr_mult=0, w_dense=0.15))
    tenv.reset(seed=0)
    tenv.step(1)                                 # открыли
    prev_eq = tenv._prev_equity
    _, r_hold, _, _, i_hold = tenv.step(1)       # держим (добор no-op)
    assert i_hold["event"] == "hold_pos"
    assert i_hold["R"] is None
    expected = 0.15 * 100.0 * (i_hold["equity"] - prev_eq) / tenv._start_capital
    assert abs(r_hold - expected) < 1e-6


def test_risk_fallback_without_stop():
    tenv = TradingEnv(_env(fee=0.0), RewardConfig(stop_atr_mult=0))
    tenv.reset(seed=0)
    tenv.step(1)                                 # открыли без стопа
    assert tenv._stop_price is None
    assert tenv._risk_dollars > 0                # fallback по ATR сработал


# --- Trade-penalty: штраф за сделку (анти-скальп) ---

def test_trade_penalty_default_zero():
    assert RewardConfig().trade_penalty == 0.0   # по умолчанию выключен (обратная совместимость)


def test_trade_penalty_subtracted_from_terminal():
    # терминальная награда = reward_scale * (f(R) - trade_penalty)
    tenv = TradingEnv(_env(fee=0.0), RewardConfig(stop_atr_mult=1.5, w_dense=0.0,
                                                  trade_penalty=0.3))
    tenv.reset(seed=0)
    tenv.step(1)                                 # открыли
    _, r_close, _, _, i = tenv.step(2)           # закрыли
    R = i["R"]
    f = convex_reward(R, tenv.cfg.lam_gain, tenv.cfg.lam_loss,
                      tenv.cfg.r_clamp_lo, tenv.cfg.r_clamp_hi)
    expected = tenv.cfg.reward_scale * (f - 0.3)
    assert abs(r_close - expected) < 1e-6


def test_min_hold_default_zero():
    assert RewardConfig().min_hold_bars == 0   # по умолчанию выключен (обратная совместимость)


# --- Giveback: штраф за возврат прибыли от пика (учим фиксировать профит) ---

def test_giveback_fields_default_off():
    cfg = RewardConfig()
    assert cfg.giveback_penalty == 0.0
    assert cfg.giveback_deadband == 0.0


def test_giveback_reward_penalizes_erosion_from_peak():
    tenv = TradingEnv(_env(fee=0.0), RewardConfig(giveback_penalty=0.5, giveback_deadband=0.3))
    # последовательность нереализованного R (пик растёт → откат)
    assert tenv._giveback_reward(0.0) == 0.0
    assert tenv._giveback_reward(1.0) == 0.0          # пик растёт — штрафа нет
    assert tenv._giveback_reward(2.0) == 0.0
    assert abs(tenv._giveback_reward(1.5) - 0.2) < 1e-9   # отдал 0.5, минус deadband 0.3 = 0.2
    assert abs(tenv._giveback_reward(1.0) - 0.5) < 1e-9   # всего отдал 0.7, добавка за шаг = 0.5
    assert tenv._giveback_reward(2.5) == 0.0          # новый пик → штрафа нет
    assert tenv._giveback_reward(2.5) == 0.0


def test_giveback_no_penalty_for_pure_loss():
    # пика прибыли не было → откат «вниз» не штрафуется (это работа стопа/терминала)
    tenv = TradingEnv(_env(fee=0.0), RewardConfig(giveback_penalty=0.5, giveback_deadband=0.0))
    assert tenv._giveback_reward(-1.0) == 0.0
    assert tenv._giveback_reward(-2.0) == 0.0


def test_min_hold_masks_close_until_elapsed():
    # жёсткий min-hold: первые N баров после открытия закрытие физически запрещено маской
    tenv = TradingEnv(_env(fee=0.0), RewardConfig(stop_atr_mult=0, min_hold_bars=3))
    tenv.reset(seed=0)
    _, _, _, _, i = tenv.step(1)                  # открыли лонг (steps_in_pos=1)
    assert i["event"] == "open"
    assert list(tenv.action_masks()) == [True, False, False]   # только держать
    tenv.step(0)                                  # держим (steps=2)
    assert list(tenv.action_masks()) == [True, False, False]
    tenv.step(0)                                  # держим (steps=3): min-hold истёк
    assert list(tenv.action_masks()) == [True, False, True]    # лонг: закрытие (2) разрешено


def test_exit_bonus_default_zero():
    assert RewardConfig().exit_bonus == 0.0       # по умолчанию выключен (обратная совместимость)


def test_exit_bonus_added_to_profitable_close():
    # терминальная награда += exit_bonus * max(0, R_clamped) на закрытии
    cfg = RewardConfig(stop_atr_mult=1.5, w_dense=0.0, exit_bonus=0.5)
    tenv = TradingEnv(_env(fee=0.0), cfg)
    tenv.reset(seed=0)
    tenv.step(1)                                  # открыли
    _, r_close, _, _, i = tenv.step(2)            # закрыли
    R = i["R"]
    Rc = max(cfg.r_clamp_lo, min(cfg.r_clamp_hi, R))
    f = convex_reward(R, cfg.lam_gain, cfg.lam_loss, cfg.r_clamp_lo, cfg.r_clamp_hi)
    expected = cfg.reward_scale * (f - cfg.trade_penalty + cfg.exit_bonus * max(0.0, Rc))
    assert abs(r_close - expected) < 1e-6


def test_exit_bonus_only_rewards_profit_not_loss():
    # бонус не применяется к убыточному выходу (max(0, R))
    cfg = RewardConfig(exit_bonus=0.5)
    pos_term = cfg.exit_bonus * max(0.0, 2.0)      # профит R=2 → бонус 1.0
    neg_term = cfg.exit_bonus * max(0.0, -1.0)     # убыток R=-1 → бонус 0
    assert pos_term == 1.0
    assert neg_term == 0.0


def test_small_trade_net_negative_under_penalty():
    # сделка с маленьким R (ниже порога) даёт ОТРИЦАТЕЛЬНУЮ терминальную награду
    cfg = RewardConfig(trade_penalty=0.3)
    small = cfg.reward_scale * (convex_reward(0.1, cfg.lam_gain, cfg.lam_loss,
                                              cfg.r_clamp_lo, cfg.r_clamp_hi) - cfg.trade_penalty)
    big = cfg.reward_scale * (convex_reward(2.0, cfg.lam_gain, cfg.lam_loss,
                                            cfg.r_clamp_lo, cfg.r_clamp_hi) - cfg.trade_penalty)
    assert small < 0                             # скальп штрафуется
    assert big > 0                               # крупная сделка вознаграждается
