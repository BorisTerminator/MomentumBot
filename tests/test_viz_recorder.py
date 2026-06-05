from engine.viz_recorder import VizStyle, hline, marker, series


def test_vizstyle_has_default_named_styles():
    s = VizStyle()
    assert s.styles["candle_up"]["color"] == "#3fb950"
    assert s.styles["stop"]["dash"] == "dot"
    assert s.styles["entry"]["width"] == 1.5


def test_vizstyle_override_mutates_named_style():
    s = VizStyle()
    s.override("stop", color="#ff0000", width=3)
    assert s.styles["stop"]["color"] == "#ff0000"
    assert s.styles["stop"]["width"] == 3


def test_hline_builder_shape():
    o = hline(0.1605, "СТОП", "stop")
    assert o == {"kind": "hline", "panel": "price", "y": 0.1605,
                 "label": "СТОП", "style": "stop"}


def test_marker_builder_shape():
    o = marker(7, 0.1631, "triangle-up", "entry")
    assert o["kind"] == "marker" and o["x"] == 7 and o["shape"] == "triangle-up"


def test_series_builder_targets_panel():
    o = series("volume", [1.0, 2.0, 3.0])
    assert o["kind"] == "series" and o["panel"] == "volume"
    assert o["values"] == [1.0, 2.0, 3.0]
