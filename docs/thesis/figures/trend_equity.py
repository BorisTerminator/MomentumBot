"""
Генерирует график кривой капитала трендовой стратегии против стратегии "купить и держать".
Запуск: python docs/thesis/figures/trend_equity.py
Выходной файл: docs/thesis/figures/trend_equity.png
"""
import sys
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

# Ищем файл результатов трендовой стратегии
CANDIDATE_PATHS = [
    Path("runs/trend_research.json"),
    Path("runs/trend_real.json"),
]

data = None
for p in CANDIDATE_PATHS:
    if p.exists():
        with open(p) as f:
            data = json.load(f)
        print(f"Загружены данные из: {p}")
        break

if data is None:
    print("Файл результатов не найден. Запустите сначала:")
    print("  python -m examples.trend_research")
    print("или:")
    print("  python -m examples.trend_run")
    sys.exit(1)

# Извлекаем кривые капитала
# Формат зависит от скрипта — адаптируем под фактический
equity = data.get("equity_curve") or data.get("equity") or data.get("portfolio_value")
bah = data.get("bah_curve") or data.get("buy_and_hold") or data.get("bah")
timestamps = data.get("timestamps") or data.get("dates") or list(range(len(equity)))

if equity is None:
    print("Не удалось найти кривую капитала в файле результатов.")
    print("Доступные ключи:", list(data.keys()))
    sys.exit(1)

# Нормализуем к 1.0
start = equity[0] if equity[0] != 0 else 1.0
equity_norm = [e / start for e in equity]

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(equity_norm, label="Трендовая стратегия", color="#1565C0", linewidth=2)

if bah is not None:
    bah_start = bah[0] if bah[0] != 0 else 1.0
    bah_norm = [b / bah_start for b in bah]
    ax.plot(bah_norm, label="Купить и держать", color="#9E9E9E", linewidth=1.5, linestyle="--")

ax.axhline(y=1.0, color="#cccccc", linewidth=0.8, linestyle=":")
ax.set_xlabel("Бары (1-минутные)")
ax.set_ylabel("Капитал (нормированный к 1,0)")
ax.set_title("Трендовая стратегия против «Купить и держать»\nDOGE/USDT, 2025–2026")
ax.legend(loc="upper left")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:.1f}×"))
plt.tight_layout()

out = Path("docs/thesis/figures/trend_equity.png")
out.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Сохранено: {out}")
