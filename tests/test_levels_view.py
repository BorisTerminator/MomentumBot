from engine.levels.types import (HLevel, LevelView, Line, Formation,
                                  FormationType)

GREEN = "#26a69a"
RED = "#ef5350"


def _lv(price, strength, touches=1):
    return HLevel(price=price, strength=strength, touches=touches,
                  last_touch=0, created_at=0)


def _hlines(overlays):
    return [o for o in overlays if o["kind"] == "hline"]


def test_support_below_price_is_green_resistance_above_is_red():
    view = LevelView(levels=[_lv(5.0, 1.0), _lv(15.0, 1.0)],
                     channel=None, price=10.0)
    by_y = {o["y"]: o for o in _hlines(view.to_overlays(0, 100))}
    assert by_y[5.0]["style"]["color"] == GREEN       # below price -> support
    assert by_y[15.0]["style"]["color"] == RED        # above price -> resistance


def test_width_and_opacity_grow_with_strength():
    view = LevelView(levels=[_lv(5.0, 1.0), _lv(15.0, 3.0)],
                     channel=None, price=10.0)
    by_y = {o["y"]: o for o in _hlines(view.to_overlays(0, 100))}
    weak, strong = by_y[5.0]["style"], by_y[15.0]["style"]
    assert strong["width"] > weak["width"]
    assert strong["opacity"] > weak["opacity"]
    # strongest level pegs the top of the ramp
    assert strong["width"] == 3.5
    assert strong["opacity"] == 1.0


def test_label_only_on_main_levels():
    view = LevelView(levels=[_lv(5.0, 0.4), _lv(15.0, 1.0)],
                     channel=None, price=10.0, main_frac=0.6)
    by_y = {o["y"]: o for o in _hlines(view.to_overlays(0, 100))}
    assert by_y[15.0].get("label")        # main -> labelled
    assert not by_y[5.0].get("label")     # secondary -> no label


def test_channel_yields_two_polylines():
    support = Line(t0=0, p0=1.0, t1=10, p1=1.0)
    resistance = Line(t0=0, p0=2.0, t1=10, p1=2.0)
    chan = Formation(type=FormationType.RANGE, support=support,
                     resistance=resistance, window_days=1, touches_support=3,
                     touches_resistance=3, confidence=6.0, created_at=0,
                     broken=False, broken_at=None)
    view = LevelView(levels=[], channel=chan, price=1.5)
    polylines = [o for o in view.to_overlays(0, 10) if o["kind"] == "polyline"]
    assert len(polylines) == 2
