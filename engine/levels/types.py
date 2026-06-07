from dataclasses import dataclass, field
from enum import Enum


class SwingKind(Enum):
    HIGH = "high"
    LOW = "low"


class FormationType(Enum):
    RANGE = "range"
    ASCENDING = "ascending"
    DESCENDING = "descending"
    CONTRACTING = "contracting"
    NONE = "none"


@dataclass
class Swing:
    time: int
    price: float
    kind: SwingKind
    confirmed_at: int
    volume: float = 0.0


@dataclass
class HLevel:
    """Горизонтальный уровень реестра. Сторона (поддержка/сопротивление) не
    хранится — определяется в момент показа по позиции цены."""
    price: float
    strength: float
    touches: int
    last_touch: int
    created_at: int


@dataclass
class Line:
    t0: int
    p0: float
    t1: int
    p1: float
    touches: int = 0
    members: tuple = ()

    def value_at(self, t: int) -> float:
        if self.t1 == self.t0:
            return self.p0
        slope = (self.p1 - self.p0) / (self.t1 - self.t0)
        return self.p0 + slope * (t - self.t0)


@dataclass
class Formation:
    type: FormationType
    support: "Line | None"
    resistance: "Line | None"
    window_days: int
    touches_support: int
    touches_resistance: int
    confidence: float
    created_at: int
    broken: bool
    broken_at: "int | None"
    inner_lines: list = field(default_factory=list)

    def to_overlays(self, t_from, t_to):
        """Две polyline-границы в координатах ВРЕМЕНИ (мс): эндпойнты на
        [t_from, t_to] через value_at. Визуализатор сам маппит время -> X."""
        out = []
        for line, style in ((self.support, "buy_limit"),
                            (self.resistance, "sell_limit")):
            if line is None:
                continue
            out.append({
                "kind": "polyline", "panel": "price", "style": style,
                "points": [[t_from, line.value_at(t_from)],
                           [t_to, line.value_at(t_to)]],
            })
        return out


def _lerp(a, b, t):
    return a + (b - a) * t


# Цвета стороны уровня относительно цены.
_SUPPORT_COLOR = "#26a69a"      # зелёный — уровень ниже цены (поддержка)
_RESISTANCE_COLOR = "#ef5350"   # красный — уровень выше цены (сопротивление)


@dataclass
class LevelView:
    """Склейка реестра горизонталей и наклонного канала (Спек №2.1, §6)."""
    levels: list                 # list[HLevel]
    channel: "Formation | None"
    price: float
    main_frac: float = 0.6       # порог «главного» уровня (из LevelConfig)

    def to_overlays(self, t_from, t_to):
        """hline на каждый уровень (цвет по стороне, толщина/прозрачность ∝
        сила, подпись только у главных) + две polyline канала."""
        out = []
        max_s = max((lv.strength for lv in self.levels), default=0.0)
        for lv in self.levels:
            norm = lv.strength / max_s if max_s > 0 else 0.0
            is_support = self.price > lv.price
            color = _SUPPORT_COLOR if is_support else _RESISTANCE_COLOR
            width = _lerp(1.0, 3.5, norm)
            opacity = _lerp(0.25, 1.0, norm)
            is_main = max_s > 0 and norm >= self.main_frac
            out.append({
                "kind": "hline", "panel": "price",
                "style": {"color": color, "width": width, "opacity": opacity},
                "opacity": opacity,
                "y": lv.price,
                "label": f"{lv.price:.6g}" if is_main else "",
            })
        if self.channel is not None:
            out.extend(self.channel.to_overlays(t_from, t_to))
        return out
