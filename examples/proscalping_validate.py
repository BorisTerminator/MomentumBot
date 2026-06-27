"""Walk-forward валидация пробоя — отвечает на вопрос «работает или нет».

Три НЕПЕРЕСЕКАЮЩИХСЯ окна:
  train    : отбор универсума (select_universe.py, уже сделан)
  validate : ВЫБОР конфига (impulse_min_atr, stop_mult) по сетке
  test     : ОДИН замер выбранного конфига на нетронутых данных + статистика

Критерии PASS (зафиксированы ДО прогона; test, slip=0.10%, политика be_runner):
  (1) mean net%/trade > 0
  (2) бутстрэп 5-й перцентиль среднего > 0   (плюс статистически отличим от нуля)
  (3) drop-one-coin: > 0 при удалении ЛЮБОЙ одной монеты  (не висит на 1 монете)
  (4) >= 80 сделок
Иначе FAIL — механический OHLCV-пробой не подтверждён, ставим точку.
"""
from __future__ import annotations

import numpy as np

from proscalping_probe import ProbeConfig, score_window, net_pct_series, to_ms

VALIDATE = ("2026-03-16", "2026-04-30")
TEST = ("2026-05-01", "2026-06-15")
SLIP = 0.001
POLICY = "be_runner"
GRID_IMP = [4.0, 5.0, 6.0]
GRID_STOP = [1.5, 2.0, 2.5]


def win_ms(w):
    return to_ms(w[0]), to_ms(w[1]) + 24 * 3600 * 1000 - 1


def bootstrap_ci(x, n=5000, lo=5, hi=95, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), (n, len(x)))
    means = x[idx].mean(axis=1)
    return np.percentile(means, [lo, 50, hi])


def main():
    vs, ve = win_ms(VALIDATE)
    ts, te = win_ms(TEST)

    print("=" * 70)
    print(f"VALIDATE {VALIDATE} — выбор конфига по сетке ({POLICY}, slip={SLIP*100:.2f}%)")
    print("=" * 70)
    best = None
    for imp in GRID_IMP:
        for sm in GRID_STOP:
            cfg = ProbeConfig(impulse_min_atr=imp, stop_mult=sm)
            df = score_window(cfg, vs, ve)
            if len(df) < 30:
                print(f"  imp>={imp} stop={sm}: n={len(df)} (мало, пропуск)")
                continue
            m = net_pct_series(df, cfg, POLICY, SLIP).mean()
            print(f"  imp>={imp} stop={sm}: n={len(df):<4} mean={m*100:+.3f}%")
            if best is None or m > best[0]:
                best = (m, imp, sm)

    _, imp, sm = best
    cfg = ProbeConfig(impulse_min_atr=imp, stop_mult=sm)
    print(f"\n>>> Выбран на validate: impulse>={imp}, stop_mult={sm}")

    print("\n" + "=" * 70)
    print(f"TEST {TEST} — единственный замер выбранного конфига")
    print("=" * 70)
    dft = score_window(cfg, ts, te)
    x = net_pct_series(dft, cfg, POLICY, SLIP).to_numpy()
    print(f"n сделок: {len(x)}")
    print(f"mean net%/trade: {x.mean()*100:+.3f}%   median: {np.median(x)*100:+.3f}%   "
          f"sum: {x.sum()*100:+.1f}%   winrate: {(x>0).mean()*100:.1f}%")
    lo, med, hi = bootstrap_ci(x)
    print(f"bootstrap 90% CI среднего: [{lo*100:+.3f}%, {hi*100:+.3f}%]  (медиана бутстрэпа {med*100:+.3f}%)")

    print("\n--- per-symbol вклад (net%/trade на test) ---")
    dft = dft.assign(npct=x)
    g = dft.groupby("symbol")["npct"].agg(["count", "mean", "sum"])
    g[["mean", "sum"]] = g[["mean", "sum"]] * 100
    print(g.sort_values("sum", ascending=False).round(3).to_string())

    worst = None
    for sym in dft["symbol"].unique():
        mm = dft[dft["symbol"] != sym]["npct"].mean()
        if worst is None or mm < worst[1]:
            worst = (sym, mm)
    print(f"  худший drop-one: без {worst[0]} mean={worst[1]*100:+.3f}%")

    sv = np.sort(x)[::-1]
    tot = x.sum()
    if tot > 0:
        print(f"  концентрация: топ-3={sv[:3].sum()/tot*100:.0f}%  топ-5={sv[:5].sum()/tot*100:.0f}%  "
              f"без топ-5 mean={(tot-sv[:5].sum())/(len(x)-5)*100:+.3f}%")

    print("\n" + "=" * 70 + "\nВЕРДИКТ (против зафиксированных критериев)\n" + "=" * 70)
    c1 = x.mean() > 0
    c2 = lo > 0
    c3 = worst[1] > 0
    c4 = len(x) >= 80
    print(f"(1) mean>0:           {c1}   ({x.mean()*100:+.3f}%)")
    print(f"(2) bootstrap lo>0:   {c2}   ({lo*100:+.3f}%)")
    print(f"(3) drop-one-coin>0:  {c3}   (худший {worst[1]*100:+.3f}%)")
    print(f"(4) n>=80:            {c4}   ({len(x)})")
    if c1 and c2 and c3 and c4:
        print("\n=> PASS: пробой даёт УСТОЙЧИВЫЙ плюс OOS. Строим фильтры/RL для отбора входов.")
    elif c1 and c4:
        print("\n=> МАРГИНАЛЬНО: плюс есть, но НЕустойчив (CI задевает ноль / висит на монетах).")
        print("   Хрупкий convex-хвост: торгуемо только при идеальном захвате раннеров.")
    else:
        print("\n=> FAIL: механический OHLCV-пробой OOS не работает. Точка.")
        print("   Реальный эдж (если есть) — в стакане (L2) или на другом масштабе.")


if __name__ == "__main__":
    main()
