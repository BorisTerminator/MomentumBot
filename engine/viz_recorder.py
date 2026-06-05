from dataclasses import dataclass, field


_DEFAULT_STYLES = {
    "candle_up":   {"color": "#3fb950"},
    "candle_down": {"color": "#f85149"},
    "forming":     {"color": "#8b949e", "dash": "dot"},
    "stop":        {"color": "#d29922", "width": 2,   "dash": "dot"},
    "target":      {"color": "#2dd4bf", "width": 1.5, "dash": "dash"},
    "entry":       {"color": "#58a6ff", "width": 1.5, "dash": "dash"},
    "buy_limit":   {"color": "#3fb950", "width": 1.5, "dash": "dash"},
    "sell_limit":  {"color": "#f85149", "width": 1.5, "dash": "dash"},
}


@dataclass
class VizStyle:
    """Именованная таблица стилей → сериализуется в meta.styles."""
    styles: dict = field(
        default_factory=lambda: {k: dict(v) for k, v in _DEFAULT_STYLES.items()})

    def override(self, name: str, **kw) -> "VizStyle":
        self.styles.setdefault(name, {}).update(kw)
        return self


# --- примитивы рисования (API оверлеев) ---

def hline(y, label, style, panel="price"):
    return {"kind": "hline", "panel": panel, "y": y, "label": label, "style": style}


def marker(x, y, shape, style, panel="price"):
    return {"kind": "marker", "panel": panel, "x": x, "y": y,
            "shape": shape, "style": style}


def polyline(points, style, panel="price"):
    return {"kind": "polyline", "panel": panel, "points": points, "style": style}


def band(y0, y1, label, style, panel="price"):
    return {"kind": "band", "panel": panel, "y0": y0, "y1": y1,
            "label": label, "style": style}


def series(panel, values, style="series"):
    return {"kind": "series", "panel": panel, "values": values, "style": style}


def label(x, y, text, style, panel="price"):
    return {"kind": "label", "panel": panel, "x": x, "y": y,
            "text": text, "style": style}
