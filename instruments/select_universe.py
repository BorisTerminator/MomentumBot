"""Отбор универсума волатильных альтов БЕЗ lookahead.

Правило отбора использует ТОЛЬКО train-окно (данные строго до начала теста):
  1. кандидаты = USDT-перпы, существующие сегодня, с дневным оборотом в train-окне
     выше порога (торгуемость in-sample);
  2. ранжируем по средней дневной амплитуде (high-low)/close за train-окно;
  3. берём top-N как универсум.

Тест зонда потом гоняется на held-out окне (TEST_*), которое в отбор НЕ входит.

Survivorship-оговорка: список символов берётся из сегодняшних тикеров, т.е. монеты,
делистнутые до сегодня, в выборку не попадают. Для зонда это принято и отмечено.
"""
from __future__ import annotations

import json

from bybit_download import download_klines, linear_usdt_tickers

# ── окна ─────────────────────────────────────────────────────────────────────
TRAIN_START, TRAIN_END = "2026-01-01", "2026-03-15"   # отбор универсума
TEST_START, TEST_END = "2026-03-16", "2026-06-15"     # held-out (зонд)

# ── пороги отбора ────────────────────────────────────────────────────────────
PREFILTER_TURNOVER = 5e6     # сегодняшний оборот, только чтобы не качать мёртвые
MIN_TRAIN_TURNOVER = 3e6     # средний дневной оборот in-sample (торгуемость)
MIN_TRAIN_DAYS = 60          # требуем почти полную train-историю (нет свежих листингов)
TOP_N = 30
EXCLUDE = {"BTCUSDT", "ETHUSDT", "USDCUSDT", "USDEUSDT"}  # мажоры/стейблы

OUT = "universe.json"


def main():
    tickers = linear_usdt_tickers()
    cands = sorted(
        (t["symbol"] for t in tickers
         if float(t["turnover24h"]) > PREFILTER_TURNOVER and t["symbol"] not in EXCLUDE),
        key=str)
    print(f"Кандидатов после префильтра (today turnover>{PREFILTER_TURNOVER:.0e}): {len(cands)}")

    rows = []
    for i, sym in enumerate(cands):
        try:
            df = download_klines(sym, "D", TRAIN_START, TRAIN_END, quiet=True)
        except Exception as e:
            print(f"  [skip] {sym}: {e}")
            continue
        if len(df) < MIN_TRAIN_DAYS:
            continue
        rng_pct = ((df["High"] - df["Low"]) / df["Close"]).mean()
        turn = df["Quote Asset Volume"].mean()
        if turn < MIN_TRAIN_TURNOVER:
            continue
        rows.append((sym, float(rng_pct), float(turn), len(df)))
        if (i + 1) % 20 == 0:
            print(f"  ...обработано {i+1}/{len(cands)}")

    rows.sort(key=lambda r: r[1], reverse=True)  # по дневной амплитуде, train-only
    universe = [r[0] for r in rows[:TOP_N]]

    print(f"\n=== Топ-{TOP_N} по средней дневной амплитуде (train {TRAIN_START}..{TRAIN_END}) ===")
    print(f"{'symbol':<14}{'range%/day':>12}{'turnover$M':>14}{'days':>6}")
    for sym, rng, turn, n in rows[:TOP_N]:
        print(f"{sym:<14}{rng*100:>11.2f}%{turn/1e6:>13.1f}{n:>6}")

    with open(OUT, "w") as f:
        json.dump({
            "train": [TRAIN_START, TRAIN_END],
            "test": [TEST_START, TEST_END],
            "universe": universe,
            "ranking": [{"symbol": s, "range_pct_day": r, "turnover_usd": t, "days": n}
                        for s, r, t, n in rows[:TOP_N]],
        }, f, indent=2)
    print(f"\nСохранено: {OUT} (универсум из {len(universe)} монет)")


if __name__ == "__main__":
    main()
