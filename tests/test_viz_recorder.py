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


from engine.state import MarketState, Bar
from engine.orders import Position, Side
from engine.config import SimConfig
from engine.viz_recorder import VizRecorder


def _state(price, **kw):
    base = dict(now=0, price=price, closed_5m=[], forming_5m=None,
                new_5m_closed=False, positions=[], equity=1000.0,
                cash=1000.0, open_orders=[], fills=[])
    base.update(kw)
    return MarketState(**base)


def test_frame_core_fields():
    rec = VizRecorder(SimConfig(), window=120)
    forming = Bar(open_time=0, open=0.1, high=0.11, low=0.09,
                  close=0.105, volume=3.0, close_time=59_999)
    rec.capture(_state(0.105, now=59_999, forming_5m=forming))
    f = rec._frames[0]
    assert f["i"] == 0 and f["t"] == 59_999 and f["price"] == 0.105
    assert f["n_closed"] == 0 and f["is_close"] is False
    assert f["forming"]["c"] == 0.105 and f["forming"]["v"] == 3.0


def test_header_flat_when_no_position():
    rec = VizRecorder(SimConfig())
    rec.capture(_state(0.10))
    h = rec._frames[0]["header"]
    assert h["position"] == "—"
    assert h["entry"] is None and h["pnl_pct"] is None


def test_header_long_pnl_pct():
    pos = Position(id=1, side=Side.BUY, qty=250.0,
                   entry_price=0.16310, entry_time=0)
    rec = VizRecorder(SimConfig())
    rec.capture(_state(0.16692, positions=[pos]))   # +2.342%
    h = rec._frames[0]["header"]
    assert h["entry"] == 0.16310
    assert abs(h["pnl_pct"] - 2.342) < 0.01
    assert h["position"] == "LONG 250"


def test_header_short_pnl_sign_positive_when_price_falls():
    pos = Position(id=1, side=Side.SELL, qty=100.0,
                   entry_price=0.100, entry_time=0)
    rec = VizRecorder(SimConfig())
    rec.capture(_state(0.099, positions=[pos]))     # short, price down -> +1%
    assert rec._frames[0]["header"]["pnl_pct"] > 0


from engine.orders import Order, Fill
from engine.viz_recorder import band


def test_overlays_entry_stop_target_and_limits():
    pos = Position(id=1, side=Side.BUY, qty=250.0,
                   entry_price=0.1631, entry_time=0)
    order = Order(id=2, side=Side.SELL, price=0.1685, qty=250.0)
    rec = VizRecorder(SimConfig())
    rec.capture(_state(0.165, positions=[pos], open_orders=[order]),
                stop=0.1605, target=0.1672)
    ov = rec._frames[0]["overlays"]
    pairs = {(o["kind"], o.get("label")) for o in ov}
    assert ("hline", "ВХОД") in pairs
    assert ("hline", "СТОП") in pairs
    assert ("hline", "ЦЕЛЬ") in pairs
    assert ("hline", "SELL LIMIT") in pairs
    h = rec._frames[0]["header"]
    assert h["stop"] == 0.1605 and h["target"] == 0.1672


def test_fill_marker_is_static_layer_not_per_frame():
    # маркеры сделок отдаются ОДИН раз статическим слоем doc["markers"], а НЕ копируются
    # в каждый кадр (иначе O(кадры×маркеры) раздувает JSON до гигабайтов)
    fill = Fill(order_id=1, side=Side.BUY, price=0.099, qty=100.0,
                fee=0.02, time=59_999)
    rec = VizRecorder(SimConfig())
    rec.capture(_state(0.099, fills=[fill]))
    rec.capture(_state(0.100))
    # в кадрах маркеров нет
    assert not any(o["kind"] == "marker"
                   for fr in rec._frames for o in fr["overlays"])
    # а в экспорте — ровно один статический маркер
    doc = rec.export(None)
    assert len(doc["markers"]) == 1 and doc["markers"][0]["shape"] == "triangle-up"


def test_extra_overlays_passthrough():
    rec = VizRecorder(SimConfig())
    rec.capture(_state(0.10), extra=[band(0.10, 0.11, "RANGE", "entry")])
    assert any(o["kind"] == "band" for o in rec._frames[0]["overlays"])


import json


def test_export_writes_valid_doc(tmp_path):
    rec = VizRecorder(SimConfig(), symbol="DOGEUSDT", volume_panel=True)
    closed = Bar(open_time=0, open=0.1, high=0.11, low=0.09,
                 close=0.1, volume=5.0, close_time=59_999)
    rec.capture(_state(0.1, closed_5m=[closed], new_5m_closed=True))
    p = tmp_path / "run.json"
    rec.export(str(p))
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert doc["meta"]["symbol"] == "DOGEUSDT"
    assert doc["meta"]["window"] == 120
    assert any(panel["id"] == "volume" for panel in doc["meta"]["panels"])
    assert "candle_up" in doc["meta"]["styles"]
    assert len(doc["frames"]) == 1 and len(doc["bars_5m"]) == 1
    assert doc["bars_5m"][0]["v"] == 5.0


def test_export_without_volume_panel_has_only_price():
    rec = VizRecorder(SimConfig())
    rec.capture(_state(0.1))
    doc = rec.export(None)
    assert [p["id"] for p in doc["meta"]["panels"]] == ["price"]


def test_frames_deterministic_across_runs():
    def run():
        rec = VizRecorder(SimConfig())
        for i in range(3):
            rec.capture(_state(0.10 + i * 0.001, now=i))
        return rec
    a, b = run(), run()
    assert a._frames == b._frames
    assert a._bars_5m == b._bars_5m


def test_build_demo_produces_frames_with_levels():
    from examples.viz_demo import build_demo
    doc = build_demo()
    assert len(doc["frames"]) > 0
    assert len(doc["bars_5m"]) >= 1
    labels = {o.get("label")
              for f in doc["frames"] for o in f["overlays"]}
    assert "СТОП" in labels and "ЦЕЛЬ" in labels and "ВХОД" in labels
