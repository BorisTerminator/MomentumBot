from engine.levels.config import LevelConfig
from engine.levels.types import Swing, SwingKind
from engine.levels.registry import LevelRegistry


def _sw(price, vol=1.0, t=0):
    return Swing(time=t, price=price, kind=SwingKind.HIGH,
                 confirmed_at=t, volume=vol)


def _cfg(**kw):
    base = dict(cluster_tol_atr_mult=0.5, decay_half_life_bars=2016,
                prune_strength=0.3, main_frac=0.6, vol_weight_floor=0.5,
                vol_weight_cap=3.0, max_levels=12)
    base.update(kw)
    return LevelConfig(**base)


def test_clusters_nearby_swings_into_one_level():
    reg = LevelRegistry(_cfg())
    # atr=2 -> tol=1.0; three swings within a band cluster into one level
    reg.update([_sw(10.0), _sw(10.5), _sw(9.8)], atr=2.0, vol_sma=1.0, now=1)
    assert len(reg.levels) == 1
    lv = reg.levels[0]
    assert lv.touches == 3
    assert abs(lv.price - 10.1) < 0.6        # weighted centre inside the band


def test_distant_swings_make_separate_levels():
    reg = LevelRegistry(_cfg())
    reg.update([_sw(10.0), _sw(20.0)], atr=2.0, vol_sma=1.0, now=1)
    assert len(reg.levels) == 2


def test_revive_increases_strength():
    reg = LevelRegistry(_cfg())
    reg.update([_sw(10.0)], atr=2.0, vol_sma=1.0, now=1)
    s1 = reg.levels[0].strength
    reg.update([_sw(10.0)], atr=2.0, vol_sma=1.0, now=2)
    assert reg.levels[0].strength > s1
    assert reg.levels[0].touches == 2


def test_decay_reduces_strength_without_touches():
    reg = LevelRegistry(_cfg(decay_half_life_bars=1))   # decay = 0.5 per bar
    reg.update([_sw(10.0)], atr=2.0, vol_sma=1.0, now=1)
    s1 = reg.levels[0].strength
    reg.update([], atr=2.0, vol_sma=1.0, now=2)
    assert reg.levels[0].strength < s1


def test_merging_levels_that_converge():
    reg = LevelRegistry(_cfg())
    # tight tol first -> two distinct levels at 10.0 and 10.4
    reg.update([_sw(10.0), _sw(10.4)], atr=0.2, vol_sma=1.0, now=1)
    assert len(reg.levels) == 2
    # wider tol on a later bar -> the two collapse into one
    reg.update([], atr=2.0, vol_sma=1.0, now=2)
    assert len(reg.levels) == 1


def test_prune_drops_levels_below_threshold():
    reg = LevelRegistry(_cfg(decay_half_life_bars=1, prune_strength=0.6))
    reg.update([_sw(10.0)], atr=2.0, vol_sma=1.0, now=1)   # strength ~1.0
    reg.update([], atr=2.0, vol_sma=1.0, now=2)            # decays to ~0.5 < 0.6
    assert reg.levels == []


def test_rank_main_vs_secondary():
    reg = LevelRegistry(_cfg())
    # one strong (3 touches) and one weak (1 touch) far apart
    reg.update([_sw(10.0), _sw(10.0), _sw(10.0), _sw(50.0)],
               atr=2.0, vol_sma=1.0, now=1)
    by_price = {round(lv.price): lv for lv in reg.levels}
    strong, weak = by_price[10], by_price[50]
    assert reg.is_main(strong) is True
    assert reg.is_main(weak) is False


def test_respects_max_levels_keeping_strongest():
    reg = LevelRegistry(_cfg(max_levels=2))
    reg.update([_sw(10.0, vol=3.0), _sw(20.0, vol=2.0), _sw(30.0, vol=1.0)],
               atr=2.0, vol_sma=1.0, now=1)
    assert len(reg.levels) == 2
    prices = sorted(round(lv.price) for lv in reg.levels)
    assert prices == [10, 20]      # weakest (30) dropped
