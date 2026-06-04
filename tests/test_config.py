from engine.config import SimConfig

def test_defaults():
    c = SimConfig()
    assert c.lookback_5m == 288
    assert c.maker_fee == 0.0022
    assert c.starting_capital == 1000.0
    assert c.price_tick == 0.00001

def test_override():
    c = SimConfig(lookback_5m=100, maker_fee=0.0)
    assert c.lookback_5m == 100
    assert c.maker_fee == 0.0
