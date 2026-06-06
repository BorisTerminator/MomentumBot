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
