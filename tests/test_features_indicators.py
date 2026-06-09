from engine.features.indicators import rsi, ema_update


def test_rsi_all_gains_is_100():
    closes = [float(i) for i in range(1, 20)]   # strictly increasing
    assert abs(rsi(closes, period=14) - 100.0) < 1e-9


def test_rsi_all_losses_is_0():
    closes = [float(i) for i in range(20, 1, -1)]  # strictly decreasing
    assert abs(rsi(closes, period=14) - 0.0) < 1e-9


def test_rsi_flat_is_50():
    closes = [10.0] * 20                          # no movement
    assert abs(rsi(closes, period=14) - 50.0) < 1e-9


def test_rsi_known_value():
    # alternating +2 / -1 deltas over period=4 -> avg_gain=2, avg_loss=1, rs=2
    closes = [10, 12, 11, 13, 12]
    # last 4 deltas: +2,-1,+2,-1 -> gains=4/4=1, losses=2/4=0.5, rs=2, rsi=100-100/3
    assert abs(rsi(closes, period=4) - (100 - 100 / 3)) < 1e-9


def test_rsi_uses_only_last_period_deltas():
    base = [10.0, 11.0, 12.0]
    a = rsi([5.0] + base, period=2)
    b = rsi([999.0] + base, period=2)
    assert a == b   # value before the window must not matter


def test_ema_update_step():
    # period=9 -> alpha = 2/10 = 0.2
    assert abs(ema_update(10.0, 20.0, 9) - 12.0) < 1e-9


def test_ema_update_stays_at_value_when_equal():
    assert ema_update(15.0, 15.0, 12) == 15.0
