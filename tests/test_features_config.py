from engine.features.config import FeatureConfig


def test_defaults_match_spec():
    cfg = FeatureConfig()
    assert cfg.atr_period == 14
    assert cfg.rsi_period == 14
    assert cfg.ema_fast == 12
    assert cfg.ema_slow == 26
    assert cfg.ret_horizons == (1, 2, 6)
    assert cfg.vol_sma_period == 20
    assert cfg.vol_sma_short == 5
    assert cfg.vol_sma_long == 20
    assert cfg.atr_sma_period == 50
    assert cfg.dist_clamp_atr == 5.0
    assert cfg.ret_clamp_atr == 5.0
    assert cfg.rvol_clamp == 5.0
    assert cfg.upnl_clamp_atr == 10.0
    assert cfg.pos_bars_cap == 288
    assert cfg.exposure_clamp == 2.0
    assert cfg.stack_n == 1
    # эхолокация (Спек №3.1)
    assert cfg.wall_dist_clamp_pct == 0.05
    assert cfg.reach_clamp_pct == 0.15
    assert cfg.echo_clamp == 2.0
    assert cfg.corridor_clamp == 1.5
    assert cfg.corridor_atr_k == 5.0


def test_exposure_disabled_by_default():
    assert FeatureConfig().include_exposure is False


def test_overrides():
    cfg = FeatureConfig(stack_n=5, include_exposure=True)
    assert cfg.stack_n == 5
    assert cfg.include_exposure is True
