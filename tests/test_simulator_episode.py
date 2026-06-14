import random

from engine.config import SimConfig, EpisodeConfig
from engine.simulator import Simulator
from engine.state import Bar

FIVE_MIN_MS = 300_000


def _bars(n):
    out = []
    for i in range(n):
        t = i * 60_000
        out.append(Bar(open_time=t, open=1.0, high=1.0, low=1.0, close=1.0,
                       volume=1.0, close_time=t + 59_999))
    return out


def _cfg():
    # маленький эпизод, чтобы тест был быстрым
    return EpisodeConfig(val_frac=0.2, warmup_bars=10, episode_bars=20,
                         last_day_guard=5)


def test_default_episode_is_whole_series():
    bars = _bars(100)
    sim = Simulator(bars, SimConfig())
    assert sim._start == 0 and sim._episode_start == 0
    assert sim._end == 100 and sim._i == 0


def test_random_episode_respects_bounds():
    bars = _bars(200)
    ep = _cfg()
    sim = Simulator(bars, SimConfig(), ep)
    rng = random.Random(0)
    for _ in range(50):
        warm, start, end = sim.random_episode(rng)
        # старт в допустимом диапазоне train, не в последнем дне
        assert ep.warmup_bars <= start < sim.n_train - ep.last_day_guard + 5
        assert start < sim.n_train                 # не в валидации
        assert warm == start - ep.warmup_bars      # слева есть прогрев
        assert warm >= 0
        assert end <= sim.n_train                  # эпизод не лезет в валидацию
        assert sim._i == warm                      # курсор на начале прогрева


def test_random_episode_starts_on_5m_boundary():
    bars = _bars(200)
    sim = Simulator(bars, SimConfig(), _cfg())
    rng = random.Random(1)
    for _ in range(20):
        _, start, _ = sim.random_episode(rng)
        assert bars[start].open_time % FIVE_MIN_MS == 0


def test_random_episode_reproducible_with_seed():
    bars = _bars(200)
    sim = Simulator(bars, SimConfig(), _cfg())
    a = sim.random_episode(random.Random(42))
    b = sim.random_episode(random.Random(42))
    assert a == b


def test_episode_runs_to_end():
    bars = _bars(200)
    sim = Simulator(bars, SimConfig(), _cfg())
    _, _, end = sim.random_episode(random.Random(7))
    steps = 0
    while not sim.done():
        sim.step()
        steps += 1
    assert sim._i == end
    assert steps == end - sim._start
