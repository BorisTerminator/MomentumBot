import numpy as np

from examples.horizon_student_probe import (
    DATA, build_dataset, fit_eval, htf_features, labels, thr_for, tradeable_net,
)


def test_labels_sign_deadband_and_tail():
    close = np.array([100., 101., 100., 110., 100.])  # n=5
    y, mask = labels(close, h=1, thr=0.02)            # порог 2%
    # fwd: +1%, -0.99%, +10%, -9.09%, (хвост)
    assert y[0] == 1 and y[1] == 0 and y[2] == 1 and y[3] == 0
    assert mask[0] == False     # |+1%| < 2% -> дедбенд
    assert mask[1] == False     # |-0.99%| < 2% -> дедбенд
    assert mask[2] == True      # +10% >= 2%
    assert mask[3] == True      # -9.09% >= 2%
    assert mask[4] == False     # хвост: i+h >= n


def test_thr_scales_with_horizon():
    assert thr_for(60) < thr_for(1440)   # дневной порог больше часового


def test_htf_no_lookahead():
    class B:
        def __init__(self, c):
            self.high = c * 1.001; self.low = c * 0.999; self.close = c

    rng = np.random.default_rng(0)
    base = [B(c) for c in 100 + np.cumsum(rng.normal(0, 0.5, 6000))]
    m_full, names = htf_features(base)
    # добавляем БУДУЩИЕ бары — строки прошлого не должны измениться
    extra = [B(c) for c in 100 + np.cumsum(rng.normal(0, 0.5, 200))]
    m_more, _ = htf_features(base + extra)
    i = 5000
    assert np.allclose(m_full[i], m_more[i], equal_nan=True), "утечка будущего в HTF-фичи!"
    assert len(names) == m_full.shape[1] and m_full.shape[0] == len(base)


def test_build_dataset_shapes_and_alignment():
    from engine.loader import load_1m
    from engine.config import SimConfig, EpisodeConfig
    from engine.levels.config import LevelConfig
    from engine.features import FeatureConfig

    bars = load_1m(DATA)[:20000]
    sim = SimConfig(maker_fee=0.0002, taker_fee=0.0002, slippage=0.0001, starting_capital=1000.0)
    epi = EpisodeConfig(val_frac=0.15, warmup_bars=1*1440, episode_bars=2*1440, last_day_guard=1440)
    d = build_dataset(bars, sim, LevelConfig(), FeatureConfig(stack_n=5), epi)

    assert d["X"].shape[0] == len(d["idx"]) > 0
    assert d["X"].shape[1] == 67 + len(d["htf_names"])
    assert d["X"].dtype == np.float32
    assert d["idx"].max() < len(bars) and (np.diff(d["idx"]) > 0).all()  # строго растут
    assert len(d["close"]) == len(bars)


def test_fit_eval_separable_gives_high_auc():
    rng = np.random.default_rng(0)
    Xtr = rng.normal(size=(2000, 5)).astype(np.float32)
    ytr = (Xtr[:, 0] > 0).astype(np.int8)            # сигнал в 0-й фиче
    Xva = rng.normal(size=(800, 5)).astype(np.float32)
    yva = (Xva[:, 0] > 0).astype(np.int8)
    r = fit_eval(Xtr, ytr, Xva, yva)
    assert r["gbm_auc"] > 0.9 and r["lin_auc"] > 0.9
    assert hasattr(r["model"], "predict_proba")


def test_tradeable_net_runs():
    from engine.config import SimConfig, EpisodeConfig
    from engine.levels.config import LevelConfig
    from engine.features import FeatureConfig
    from engine.loader import load_1m

    bars = load_1m(DATA)[:30000]
    sim = SimConfig(maker_fee=0.0002, taker_fee=0.0002, slippage=0.0001, starting_capital=1000.0)
    epi = EpisodeConfig(val_frac=0.15, warmup_bars=1*1440, episode_bars=2*1440, last_day_guard=1440)
    d = build_dataset(bars, sim, LevelConfig(), FeatureConfig(stack_n=5), epi)
    y, mask = labels(d["close"], 60, thr_for(60))
    ys, m = y[d["idx"]], mask[d["idx"]]
    r = fit_eval(d["X"][m], ys[m], d["X"][m], ys[m])     # обучаем на чём есть (санити)
    out = tradeable_net(r["model"], bars[25000:], sim, LevelConfig(),
                        FeatureConfig(stack_n=5), epi)
    assert "net_pct" in out and "win_rate" in out and isinstance(out["net_pct"], float)
