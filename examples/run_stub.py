"""Пример: прогон движка на загруженном 1m-файле с заглушкой-стратегией.

Запуск: python examples/run_stub.py path/to/DOGEUSDT_1m.csv
"""
import sys

from engine.loader import load_1m, validate_1m
from engine.config import SimConfig
from engine.simulator import Simulator


def main(path: str) -> None:
    bars = load_1m(path)
    report = validate_1m(bars)
    print(f"Загружено 1m-баров: {len(bars)}")
    print(f"Гэпы: {len(report.gaps)}, дубли: {len(report.duplicates)}, "
          f"немонотонность: {len(report.non_monotonic)}")

    sim = Simulator(bars, SimConfig())
    steps = 0
    closed_5m_count = 0
    while not sim.done():
        s = sim.step()
        steps += 1
        if s.new_5m_closed:
            closed_5m_count += 1
    print(f"Шагов (минуток): {steps}, закрытых 5m-баров: {closed_5m_count}")
    print(f"Финальная эквити (без сделок): {s.equity:.4f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python examples/run_stub.py <1m_csv_path>")
        sys.exit(1)
    main(sys.argv[1])
