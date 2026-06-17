import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from engine.orders import Side


_DEFAULT_STYLES = {
    "candle_up":   {"color": "#3fb950"},
    "candle_down": {"color": "#f85149"},
    "forming":     {"color": "#8b949e", "dash": "dot"},
    "stop":        {"color": "#d29922", "width": 2,   "dash": "dot"},
    "target":      {"color": "#2dd4bf", "width": 1.5, "dash": "dash"},
    "entry":       {"color": "#58a6ff", "width": 1.5, "dash": "dash"},
    "buy_limit":   {"color": "#3fb950", "width": 1.5, "dash": "dash"},
    "sell_limit":  {"color": "#f85149", "width": 1.5, "dash": "dash"},
    "anchor":      {"color": "#a371f7", "width": 2,   "dash": "solid"},
    "corridor":    {"color": "#a371f7", "width": 1,   "dash": "dot"},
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


def _ohlcv(bar):
    if bar is None:
        return None
    return {"o": bar.open, "h": bar.high, "l": bar.low,
            "c": bar.close, "v": bar.volume}


def _bar_with_time(bar):
    d = _ohlcv(bar)
    d["t"] = bar.open_time
    return d


class VizRecorder:
    def __init__(self, config, style=None, symbol="DOGEUSDT",
                 window=120, volume_panel=False):
        self.config = config
        self.style = style or VizStyle()
        self.symbol = symbol
        self.window = window
        self.volume_panel = volume_panel
        self._bars_5m: list[dict] = []
        self._frames: list[dict] = []
        self._markers: list[dict] = []

    def _header(self, pos, price, stop, target):
        if pos is None:
            return {"entry": None, "pnl_pct": None, "position": "—",
                    "stop": stop, "target": target}
        sign = 1.0 if pos.side == Side.BUY else -1.0
        pnl_pct = sign * (price - pos.entry_price) / pos.entry_price * 100.0
        position = f"{'LONG' if pos.side == Side.BUY else 'SHORT'} {pos.qty:g}"
        return {"entry": pos.entry_price, "pnl_pct": round(pnl_pct, 4),
                "position": position, "stop": stop, "target": target}

    def capture(self, state, stop=None, target=None, extra=None):
        if state.new_5m_closed and state.closed_5m:
            self._bars_5m.append(_bar_with_time(state.closed_5m[-1]))
        pos = state.positions[0] if state.positions else None

        ov = []
        if pos is not None:
            ov.append(hline(pos.entry_price, "ВХОД", "entry"))
        if stop is not None:
            ov.append(hline(stop, "СТОП", "stop"))
        if target is not None:
            ov.append(hline(target, "ЦЕЛЬ", "target"))
        for o in state.open_orders:
            st = "buy_limit" if o.side == Side.BUY else "sell_limit"
            txt = "BUY LIMIT" if o.side == Side.BUY else "SELL LIMIT"
            ov.append(hline(o.price, txt, st))
        for fll in state.fills:
            shape = "triangle-up" if fll.side == Side.BUY else "triangle-down"
            self._markers.append(
                marker(len(self._bars_5m), fll.price, shape, "entry"))
        # NB: маркеры НЕ кладём в каждый кадр — это O(кадры×маркеры) и раздувает JSON
        # до гигабайтов при тысячах сделок. Отдаём их один раз статическим слоем в export().
        if extra:
            ov.extend(extra)

        self._frames.append({
            "i": len(self._frames),
            "t": state.now,
            "price": state.price,
            "n_closed": len(self._bars_5m),
            "is_close": bool(state.new_5m_closed),
            "forming": _ohlcv(state.forming_5m),
            "header": self._header(pos, state.price, stop, target),
            "overlays": ov,
        })

    def _meta(self):
        panels = [{"id": "price", "role": "price", "height": 0.75}]
        if self.volume_panel:
            panels.append({"id": "volume", "role": "series", "height": 0.25})
        return {
            "symbol": self.symbol,
            "price_tick": self.config.price_tick,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "window": self.window,
            "panels": panels,
            "styles": self.style.styles,
        }

    def export(self, path):
        doc = {"meta": self._meta(), "bars_5m": self._bars_5m,
               "frames": self._frames, "markers": self._markers}
        if path is not None:
            Path(path).write_text(
                json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        return doc
