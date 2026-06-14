"""Разведка данных DOGEUSDT 5m: режим (тренд/пила), волатильность, buy&hold,
помесячная динамика. Нужно, чтобы выбрать тип стратегии и train/validation сплит.

Запуск: python -m examples.analyze_data
"""
import csv
import math
from datetime import datetime, timezone
from pathlib import Path

CSV5 = Path("Data") / "DOGEUSDT_bybit_5m_2025-01-01_2026-06-04.csv"


def load5():
    rows = []
    with open(CSV5, newline="") as f:
        r = csv.reader(f)
        next(r)
        for line in r:
            rows.append((int(line[0]), float(line[1]), float(line[2]),
                         float(line[3]), float(line[4]), float(line[5])))
    return rows  # (open_time, o,h,l,c,v)


def ym(ms):
    d = datetime.fromtimestamp(ms / 1000, timezone.utc)
    return f"{d.year}-{d.month:02d}"


def main():
    rows = load5()
    t0, t1 = rows[0][0], rows[-1][0]
    p0, p1 = rows[0][4], rows[-1][4]
    d0 = datetime.fromtimestamp(t0 / 1000, timezone.utc).date()
    d1 = datetime.fromtimestamp(t1 / 1000, timezone.utc).date()
    print(f"5m баров: {len(rows):,} | {d0} .. {d1}")
    print(f"цена: {p0:.5f} -> {p1:.5f} | buy&hold: {(p1/p0-1)*100:+.1f}%")

    # помесячно: закрытие на конец месяца + месячная доходность
    by_month = {}
    for (t, o, h, l, c, v) in rows:
        by_month[ym(t)] = c
    months = sorted(by_month)
    print("\nпомесячно (close на конец, мес.доходность):")
    prev = p0
    for m in months:
        c = by_month[m]
        print(f"  {m}: {c:.5f}  {(c/prev-1)*100:+6.1f}%")
        prev = c

    # дневные доходности (по 288 баров): годовая вола, макс/мин, просадка buy&hold
    closes = [r[4] for r in rows]
    day_close = closes[287::288]
    rets = [day_close[i] / day_close[i - 1] - 1 for i in range(1, len(day_close))]
    mean = sum(rets) / len(rets)
    var = sum((x - mean) ** 2 for x in rets) / len(rets)
    sd = math.sqrt(var)
    print(f"\nдней: {len(day_close)} | дневная вола: {sd*100:.2f}% | "
          f"годовая: {sd*math.sqrt(365)*100:.0f}%")
    print(f"мин/макс close: {min(closes):.5f} / {max(closes):.5f}")

    # просадка buy&hold
    peak = closes[0]; mdd = 0.0
    for c in closes:
        peak = max(peak, c)
        mdd = min(mdd, c / peak - 1)
    print(f"buy&hold max DD: {mdd*100:.1f}%")

    # режим: Kaufman efficiency ratio на дневках (|net|/sum|шаги|), 0=пила,1=тренд
    er_window = 20
    ers = []
    for i in range(er_window, len(day_close)):
        net = abs(day_close[i] - day_close[i - er_window])
        vol = sum(abs(day_close[j] - day_close[j - 1])
                  for j in range(i - er_window + 1, i + 1))
        ers.append(net / vol if vol else 0)
    print(f"\nKaufman ER (20д) средний: {sum(ers)/len(ers):.3f} "
          f"(0=пила, 1=чистый тренд)")
    # доля времени выше 200-периодной (≈16.7ч) MA по 5m close
    ma_n = 200
    above = 0; cnt = 0
    s = sum(closes[:ma_n])
    for i in range(ma_n, len(closes)):
        s += closes[i] - closes[i - ma_n]
        ma = s / ma_n
        above += 1 if closes[i] > ma else 0
        cnt += 1
    print(f"доля 5m-баров выше MA200: {above/cnt*100:.0f}%")


if __name__ == "__main__":
    main()
