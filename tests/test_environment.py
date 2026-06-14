import random

from engine.config import SimConfig, EpisodeConfig
from engine.environment import Environment
from engine.features import FeatureConfig


def _bars(n, seed=0):
    rng = random.Random(seed)
    price = 100.0
    out = []
    from engine.state import Bar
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


def _cfgs():
    ep = EpisodeConfig(val_frac=0.2, warmup_bars=200, episode_bars=120,
                       last_day_guard=60)
    return SimConfig(), FeatureConfig(), ep


def test_step_returns_features_after_warmup():
    sim_cfg, feat_cfg, ep = _cfgs()
    env = Environment(_bars(400), sim_config=sim_cfg, feature_config=feat_cfg,
                      episode_config=ep)
    feats = None
    for _ in range(300):
        _, _, feats = env.step()
        if feats is not None:
            break
    assert feats is not None
    assert len(feats) == env.feature_dim


def test_reset_episode_warms_up_and_returns_obs():
    sim_cfg, feat_cfg, ep = _cfgs()
    env = Environment(_bars(600), sim_config=sim_cfg, feature_config=feat_cfg,
                      episode_config=ep)
    state, view, features = env.reset_episode(random.Random(0))
    # после прогрева курсор стоит ровно на старте живого эпизода
    assert env.step_index == env._sim.episode_start
    assert not env._sim.in_warmup
    assert features is not None and len(features) == env.feature_dim


def test_reset_sequential_starts_at_begin_and_spans_all():
    sim_cfg, feat_cfg, ep = _cfgs()
    bars = _bars(600)
    env = Environment(bars, sim_config=sim_cfg, feature_config=feat_cfg,
                      episode_config=ep)
    state, view, features = env.reset_sequential()
    assert features is not None
    assert env._sim._start == 0 and env._sim._end == len(bars)  # эпизод = весь ряд
    # прогон детерминированно доходит до конца ряда
    while not env.done():
        env.step()
    assert env.step_index == len(bars)


def test_reset_episode_reproducible():
    sim_cfg, feat_cfg, ep = _cfgs()
    env = Environment(_bars(600), sim_config=sim_cfg, feature_config=feat_cfg,
                      episode_config=ep)
    env.reset_episode(random.Random(42))
    a = env._sim.episode_start
    env.reset_episode(random.Random(42))
    b = env._sim.episode_start
    assert a == b
