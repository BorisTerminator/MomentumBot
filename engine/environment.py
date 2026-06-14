"""Environment — движок-фасад (Шаг 5).

Объединяет симулятор (ордера/позиции/комиссии), детектор уровней (горизонтали +
наклонный канал) и извлечение фич в одном объекте. `step()` двигает симулятор на
1 минуту, обновляет уровни и считает вектор фич — всё с гарантией no-lookahead
(поданный ордер активен лишь со следующего бара).

Четыре конфига движка передаются ЯВНО и редактируются снаружи:
  • SimConfig     — комиссии, капитал, проскальзывание, lookback;
  • LevelConfig   — детектор горизонталей и наклонного канала;
  • FeatureConfig — состав и нормировка вектора фич;
  • EpisodeConfig — нарезка ряда на эпизоды (train/val, случайный старт).
"""
import random

from engine.config import SimConfig, EpisodeConfig
from engine.simulator import Simulator
from engine.state import Bar, MarketState
from engine.orders import Order
from engine.loader import load_1m, validate_1m
from engine.levels.config import LevelConfig
from engine.levels.types import LevelView
from engine.levels.detector import LevelDetector
from engine.features import FeatureConfig, FeatureExtractor


class Environment:
    """Симулятор + детектор уровней + извлечение фич в одном объекте."""

    def __init__(
        self,
        bars_1m: list[Bar],
        sim_config: SimConfig | None = None,
        level_config: LevelConfig | None = None,
        feature_config: FeatureConfig | None = None,
        episode_config: EpisodeConfig | None = None,
    ):
        self.sim_config = sim_config or SimConfig()
        self.level_config = level_config or LevelConfig()
        self.feature_config = feature_config or FeatureConfig()
        self.episode_config = episode_config or EpisodeConfig()
        self._sim = Simulator(bars_1m, self.sim_config, self.episode_config)
        self._levels = LevelDetector(self.level_config)
        self._features = FeatureExtractor(self.feature_config)

    @classmethod
    def from_file(cls, path: str,
                  sim_config: SimConfig | None = None,
                  level_config: LevelConfig | None = None,
                  feature_config: FeatureConfig | None = None,
                  episode_config: EpisodeConfig | None = None) -> "Environment":
        """Загружает 1m-данные из CSV и создаёт Environment (с проверкой пропусков)."""
        bars = load_1m(path)
        report = validate_1m(bars)
        if report.gaps or report.non_monotonic:
            print(f"  предупреждение: пропусков={len(report.gaps)}, "
                  f"немонотонных={len(report.non_monotonic)}")
        return cls(bars, sim_config, level_config, feature_config, episode_config)

    # --- жизненный цикл ---

    def done(self) -> bool:
        """True, когда курсор дошёл до конца текущего отрезка/эпизода."""
        return self._sim.done()

    def step(self) -> tuple[MarketState, LevelView | None, list[float] | None]:
        """Один 1m-шаг: двигает симулятор, обновляет уровни, считает фичи.
        Возвращает (state, view, features). view/features=None пока мало истории."""
        state = self._sim.step()
        view = self._levels.update(state)
        features = self._features.update(state, view)
        return state, view, features

    def reset_episode(self, rng: random.Random | None = None):
        """Стартует НОВЫЙ случайный эпизод (Шаг 5) и прокручивает прогрев.

        1. Simulator выбирает случайную 5m-свечу из train как старт эпизода.
        2. Стейтовые детекторы (уровни, фичи) пересоздаются с нуля.
        3. Молча прокручиваем прогрев [warmup_start, episode_start): индикаторы
           набирают историю, агент НЕ действует и награды нет.
        Возвращает (state, view, features) последнего прогревочного бара —
        наблюдение, с которого агент примет первое решение.
        """
        self._sim.random_episode(rng)
        self._levels = LevelDetector(self.level_config)
        self._features = FeatureExtractor(self.feature_config)
        state = view = features = None
        while self._sim.in_warmup and not self._sim.done():
            state, view, features = self.step()
        return state, view, features

    def reset_sequential(self):
        """Детерминированный сброс на начало ряда + прогрев (валидация/оценка).

        В отличие от `reset_episode` — БЕЗ случайного старта: эпизод = весь ряд.
        Прокручивает прогрев до первого вектора фич и возвращает его как первое
        наблюдение. Используется для воспроизводимого прогона по val-части.
        """
        self._sim.reset_full()
        self._levels = LevelDetector(self.level_config)
        self._features = FeatureExtractor(self.feature_config)
        state = view = features = None
        while features is None and not self.done():
            state, view, features = self.step()
        return state, view, features

    # --- управление ордерами (делегируют симулятору) ---

    def submit(self, orders: list[Order]) -> None:
        """Ордера активны со СЛЕДУЮЩЕГО шага (no-lookahead)."""
        self._sim.submit(orders)

    def cancel(self, order_id: int) -> None:
        """Снять активный лимитный ордер по id."""
        self._sim.cancel(order_id)

    # --- быстрые свойства текущего состояния ---

    @property
    def equity(self) -> float:
        """Текущий капитал (mark-to-market по close последнего бара)."""
        last = self._sim._bars[self._sim._i - 1].close if self._sim._i > 0 else 0.0
        return self._sim._portfolio.equity(last)

    @property
    def step_index(self) -> int:
        """Индекс текущего 1m-бара (курсор симулятора)."""
        return self._sim._i

    @property
    def feature_dim(self) -> int:
        """Длина вектора фич (= размерность observation_space для RL)."""
        return self._features.dim

    def __repr__(self) -> str:
        return f"Environment(step={self.step_index}, done={self.done()})"
