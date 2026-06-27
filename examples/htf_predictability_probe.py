"""htf_predictability_probe — есть ли предсказуемость направления на СТАРШИХ ТФ (1ч/4ч).

Быстрая проверка ПЕРЕД RL: ресемплим 1m→1ч/4ч, считаем причинные фичи НА САМОМ ТФ,
метка = знак доходности через k баров вперёд, ученики (линейный логрег + нелинейный GBM),
честный OOS (val-хвост 15%). Если AUC≈0.5 — RL не поможет; если проблеск — стоит обучать.

Запуск: python -m examples.htf_predictability_probe
"""
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import pandas as pd

from engine.loader import load_1m
from examples.horizon_student_probe import DATA, fit_eval, labels, thr_for


def resample(bars, n):
    """1m-бары → ТФ из n минут (по индексным корзинам). OHLCV."""
    o = np.array([b.open for b in bars], dtype=np.float64)
    h = np.array([b.high for b in bars], dtype=np.float64)
    lo = np.array([b.low for b in bars], dtype=np.float64)
    c = np.array([b.close for b in bars], dtype=np.float64)
    v = np.array([b.volume for b in bars], dtype=np.float64)
    m = len(bars) // n
    o, h, lo, c, v = (a[:m * n].reshape(m, n) for a in (o, h, lo, c, v))
    return {"open": o[:, 0], "high": h.max(1), "low": lo.min(1),
            "close": c[:, -1], "volume": v.sum(1)}


def _rsi(c, p=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / p, min_periods=p).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / p, min_periods=p).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs) - 50) / 50


def tf_features(bk):
    """Причинные фичи на самом ТФ (только прошлое): моментум, RSI, ATR-режим, канал, объём."""
    c = pd.Series(bk["close"]); h = pd.Series(bk["high"]); l = pd.Series(bk["low"])
    v = pd.Series(bk["volume"])
    atr = (h - l).rolling(14, min_periods=14).mean().replace(0, np.nan)

    f = {}
    for k in (1, 2, 4, 8):
        f[f"ret_{k}"] = ((c - c.shift(k)) / atr).clip(-5, 5) / 5
    f["rsi"] = _rsi(c)
    ema_f = c.ewm(span=12, min_periods=12).mean()
    ema_s = c.ewm(span=26, min_periods=26).mean()
    f["slope"] = ((ema_f - ema_s) / atr).clip(-5, 5) / 5
    f["atr_pct"] = (atr / c * 100).clip(0, 10) / 10
    f["atr_expand"] = (atr / atr.rolling(50, min_periods=20).mean() - 1).clip(-1, 1)
    for name, w in (("donch_20", 20), ("donch_50", 50)):
        hi = h.rolling(w, min_periods=w).max(); loo = l.rolling(w, min_periods=w).min()
        f[name] = ((c - loo) / (hi - loo).replace(0, np.nan)).clip(0, 1)
    f["rvol"] = (v / v.rolling(20, min_periods=20).mean()).clip(0, 5) / 5
    f["rv"] = (c.pct_change().rolling(14, min_periods=14).std() * 100).clip(0, 10) / 10

    names = list(f.keys())
    mat = np.column_stack([f[n].to_numpy() for n in names])
    return np.nan_to_num(mat, nan=0.0).astype(np.float32), names


def run_tf(bars, n, tf_min, tag, ks=(1, 2, 4)):
    bk = resample(bars, n)
    X, names = tf_features(bk)
    close = bk["close"]
    n_bars = len(close)
    n_train = n_bars - int(n_bars * 0.15)
    is_tr = np.arange(n_bars) < n_train
    out = []
    for k in ks:
        y, mask = labels(close, k, thr_for(tf_min * k))
        tr = is_tr & mask; va = (~is_tr) & mask
        if y[tr].min() == y[tr].max() or y[va].min() == y[va].max():
            out.append(f"{tag} k={k}: вырожденный класс — пропуск"); continue
        r = fit_eval(X[tr], y[tr], X[va], y[va])
        out.append(f"{tag} k={k} ({tf_min*k//60}ч вперёд) | n_va={r['n_va']:,} | "
                   f"base={r['base_rate']:.2f} | AUC(lin)={r['lin_auc']:.3f} | "
                   f"AUC(gbm)={r['gbm_auc']:.3f} | acc={r['gbm_acc']:.3f}")
    return out, n_bars, len(names)


def main():
    bars = load_1m(DATA)
    print(f"1m-баров: {len(bars):,}")
    lines = []
    for n, tf_min, tag in ((60, 60, "1ч"), (240, 240, "4ч")):
        rows, n_bars, n_feat = run_tf(bars, n, tf_min, tag)
        print(f"\n=== {tag}: {n_bars:,} баров, {n_feat} фич ===")
        for r in rows:
            print(r); lines.append(r)

    out = root / "examples" / "probe_out" / "htf_predictability_2026-06-22.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nсохранено: {out}")


if __name__ == "__main__":
    main()
