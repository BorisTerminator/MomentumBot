"""horizon_student_probe — на каком горизонте OHLCV становится предсказуемым.

Учитель = оракул (знак будущей доходности за горизонт h). Ученик = классификатор на реальных
фичах (67 движковых + HTF-блок), учится предсказывать метку учителя. Свип h=1ч/6ч/1д/3д:
главная метрика — ROC-AUC на честном OOS (val-хвост). Где AUC>0.5 — гоним предсказания через
TradingEnv (косты MEXC) и смотрим net%. См.
docs/superpowers/specs/2026-06-22-horizon-student-probe-design.md.

Запуск: python -m examples.horizon_student_probe
"""
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

import numpy as np

# консоль Windows бывает cp1251 → нестандартные символы валят print; форсим utf-8
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


def thr_for(h: int) -> float:
    """Порог дедбенда метки, растёт с горизонтом (~√h): мелкие шумовые ходы выкидываем."""
    return 0.001 * (h / 60.0) ** 0.5      # 1ч≈0.10%, 6ч≈0.245%, 1д≈0.49%, 3д≈0.85%


def labels(close: np.ndarray, h: int, thr: float):
    """Метка направления учителя за h баров + маска валидных строк (дедбенд + хвост)."""
    close = np.asarray(close, dtype=np.float64)
    n = close.shape[0]
    fwd = np.full(n, np.nan)
    fwd[:n - h] = (close[h:] - close[:n - h]) / close[:n - h]
    y = (fwd > 0).astype(np.int8)
    mask = np.isfinite(fwd) & (np.abs(fwd) >= thr)
    return y, mask


def _clip(s, lo, hi):
    return s.clip(lower=lo, upper=hi)


def htf_features(bars):
    """Причинные HTF-фичи из 1m OHLCV (только прошлое). Возвращает (float32-матрица, имена)."""
    import pandas as pd
    close = pd.Series([b.close for b in bars], dtype="float64")
    high = pd.Series([b.high for b in bars], dtype="float64")
    low = pd.Series([b.low for b in bars], dtype="float64")

    tr = (high - low)                                   # простой масштаб волатильности
    atr = tr.rolling(1440, min_periods=60).mean().replace(0, np.nan)
    ret1m = close.pct_change()

    feats = {}
    for name, w in (("ret_1h", 60), ("ret_4h", 240), ("ret_1d", 1440), ("ret_3d", 4320)):
        feats[name] = _clip((close - close.shift(w)) / atr, -5, 5) / 5

    ema = close.ewm(span=600, min_periods=60).mean()    # ~10ч EMA
    feats["ema_slope"] = _clip((ema - ema.shift(60)) / atr, -5, 5) / 5

    for name, w in (("donch_1d", 1440), ("donch_3d", 4320)):
        hi = high.rolling(w, min_periods=60).max()
        lo = low.rolling(w, min_periods=60).min()
        feats[name] = ((close - lo) / (hi - lo).replace(0, np.nan)).clip(0, 1)

    rvol_1h = ret1m.rolling(60, min_periods=10).std()
    rvol_1d = ret1m.rolling(1440, min_periods=60).std()
    feats["rvol_1h"] = _clip(rvol_1h * 100, 0, 5) / 5
    feats["vol_regime"] = _clip(rvol_1h / rvol_1d.replace(0, np.nan), 0, 3) / 3

    hi1d = high.rolling(1440, min_periods=60).max()
    lo1d = low.rolling(1440, min_periods=60).min()
    feats["dist_hi_1d"] = _clip((hi1d - close) / atr, 0, 10) / 10
    feats["dist_lo_1d"] = _clip((close - lo1d) / atr, 0, 10) / 10

    names = list(feats.keys())
    mat = np.column_stack([feats[n].to_numpy() for n in names])
    mat = np.nan_to_num(mat, nan=0.0).astype(np.float32)
    return mat, names


from engine.config import SimConfig, EpisodeConfig         # noqa: E402
from engine.levels.config import LevelConfig                # noqa: E402
from engine.features import FeatureConfig                   # noqa: E402
from engine.environment import Environment                  # noqa: E402

DATA = str(root / "Data" / "DOGEUSDT_bybit_1m_2025-01-01_2026-06-04.csv")


def build_dataset(bars, sim, level, feat, epi):
    """Один проход среды (sequential): на каждом баре с фичами пишем [env(67) + HTF]."""
    htf_mat, htf_names = htf_features(bars)
    close = np.asarray([b.close for b in bars], dtype=np.float64)
    env = Environment(bars, sim_config=sim, level_config=level,
                      feature_config=feat, episode_config=epi)

    rows, idxs = [], []
    _, _, features = env.reset_sequential()
    while True:
        if features is not None:
            i = env.step_index - 1
            rows.append(np.concatenate([np.asarray(features, dtype=np.float32), htf_mat[i]]))
            idxs.append(i)
        if env.done():
            break
        _, _, features = env.step()

    X = np.asarray(rows, dtype=np.float32)
    return {"X": X, "idx": np.asarray(idxs, dtype=np.int64),
            "close": close, "htf_names": htf_names}


def fit_eval(Xtr, ytr, Xva, yva):
    """Линейный (логрег) и нелинейный (GBM) ученики. AUC/acc на val + обученный GBM."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score, accuracy_score

    lin = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    lin.fit(Xtr, ytr)
    gbm = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                         l2_regularization=1.0, random_state=0)
    gbm.fit(Xtr, ytr)

    p_lin = lin.predict_proba(Xva)[:, 1]
    p_gbm = gbm.predict_proba(Xva)[:, 1]
    return {"lin_auc": float(roc_auc_score(yva, p_lin)),
            "gbm_auc": float(roc_auc_score(yva, p_gbm)),
            "gbm_acc": float(accuracy_score(yva, (p_gbm > 0.5).astype(int))),
            "base_rate": float(np.mean(yva)),
            "n_tr": int(len(ytr)), "n_va": int(len(yva)), "model": gbm}


from engine.rl import RewardConfig, TradingEnv               # noqa: E402
from engine.strategy.report import summarize                 # noqa: E402

# чистая награда: без штрафов/стопа — направление полностью у ученика
_REWARD = RewardConfig(reward_scale=10.0, per_trade_episode=False, stop_atr_mult=0.0,
                       w_dense=1.0, lam_gain=0.0, lam_loss=0.0, trade_penalty=0.0,
                       min_hold_bars=0, giveback_penalty=0.0)


def tradeable_net(model, val_bars, sim, level, feat, epi, margin=0.05):
    """Прогон предсказаний ученика через TradingEnv на val_bars (косты MEXC)."""
    htf_mat, _ = htf_features(val_bars)
    env = Environment(val_bars, sim_config=sim, level_config=level,
                      feature_config=feat, episode_config=epi)
    tenv = TradingEnv(env, _REWARD)
    tenv.reset(options={"mode": "sequential"})

    def _dir(features, i):
        if features is None:
            return 0
        x = np.concatenate([np.asarray(features, dtype=np.float32), htf_mat[i]]).reshape(1, -1)
        p = float(model.predict_proba(x)[0, 1])
        return 1 if p > 0.5 + margin else (-1 if p < 0.5 - margin else 0)

    done = False
    while not done:
        feats = tenv._last_features
        desired = _dir(feats, env.step_index - 1)
        if not tenv._in_position:
            action = 1 if desired > 0 else (2 if desired < 0 else 0)
        elif tenv._side > 0:
            action = 0 if desired > 0 else 2
        else:
            action = 0 if desired < 0 else 1
        mask = tenv.action_masks()
        if not mask[action]:
            action = 0
        _, _, term, trunc, _ = tenv.step(action)
        done = term or trunc

    s = summarize(env._sim.trades)
    bh = (val_bars[-1].close / val_bars[0].close - 1.0) * 100.0
    return {"net_pct": float(s["net_pct_sum"]) if s["n"] else 0.0,
            "n_trades": int(s["n"]), "win_rate": float(s["win_rate"]) if s["n"] else 0.0,
            "equity": float(env.equity), "buy_hold": float(bh)}


HORIZONS = {"1h": 60, "6h": 360, "1d": 1440, "3d": 4320}
AUC_TRADE_THR = 0.53      # порог, выше которого гоняем net% через среду


def main():
    from engine.loader import load_1m
    sim = SimConfig(maker_fee=0.0002, taker_fee=0.0002, slippage=0.0001, starting_capital=1000.0)
    level = LevelConfig()
    feat = FeatureConfig(stack_n=5)
    epi = EpisodeConfig(val_frac=0.15, warmup_bars=1*1440, episode_bars=2*1440, last_day_guard=1440)

    bars = load_1m(DATA)
    n_train = len(bars) - int(len(bars) * epi.val_frac)
    print(f"баров: {len(bars):,} | train: {n_train:,} | val: {len(bars)-n_train:,}")

    out_dir = root / "examples" / "probe_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / "dataset_cache.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        d = {"X": z["X"], "idx": z["idx"], "close": z["close"],
             "htf_names": list(z["htf_names"])}
        print("датасет загружен из кэша")
    else:
        print("сборка датасета (проход среды по всему ряду, ~25 мин)...")
        d = build_dataset(bars, sim, level, feat, epi)
        np.savez(cache, X=d["X"], idx=d["idx"], close=d["close"],
                 htf_names=np.array(d["htf_names"], dtype=object))
        print("датасет сохранён в кэш")
    is_train = d["idx"] < n_train
    print(f"строк с фичами: {len(d['idx']):,} | фич: {d['X'].shape[1]} "
          f"(67 движковых + {len(d['htf_names'])} HTF)")

    out = out_dir / "horizon_student_2026-06-22.txt"
    header = "гор | n_train | n_val | base | AUC(lin) | AUC(gbm) | acc | net% | WR | сделок"
    lines = [header]
    out.write_text(header + "\n", encoding="utf-8")        # пишем сразу, дополняем построчно
    val_bars = bars[n_train:]
    for tag, h in HORIZONS.items():
        y, mask = labels(d["close"], h, thr_for(h))
        ys, m = y[d["idx"]], mask[d["idx"]]
        tr = is_train & m
        va = (~is_train) & m
        if ys[tr].min() == ys[tr].max() or ys[va].min() == ys[va].max():
            row = f"{tag}: вырожденный класс после дедбенда - пропуск"
        else:
            r = fit_eval(d["X"][tr], ys[tr], d["X"][va], ys[va])
            row = (f"{tag} | {r['n_tr']:,} | {r['n_va']:,} | {r['base_rate']:.2f} | "
                   f"{r['lin_auc']:.3f} | {r['gbm_auc']:.3f} | {r['gbm_acc']:.3f}")
            if r["gbm_auc"] > AUC_TRADE_THR:
                net = tradeable_net(r["model"], val_bars, sim, level, feat, epi)
                row += f" | {net['net_pct']:+.2f} | {net['win_rate']:.0f}% | {net['n_trades']}"
            else:
                row += " | -- (AUC<=thr) | -- | --"
        lines.append(row)
        print(row, flush=True)
        with out.open("a", encoding="utf-8") as f:         # дополняем файл сразу
            f.write(row + "\n")

    print(f"\nсохранено: {out}")


if __name__ == "__main__":
    main()
