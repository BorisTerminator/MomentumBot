"""Качает 5m-свечи для отобранного универсума (universe.json) в ../Data/.

Полный спан train_start..test_end: train-хвост нужен на прогрев индикаторов
перед началом held-out теста.
"""
from __future__ import annotations

import json
import os

from bybit_download import download_klines

INTERVAL = "5"
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "Data")


def main():
    with open("universe.json") as f:
        cfg = json.load(f)
    start = cfg["train"][0]
    end = cfg["test"][1]
    syms = cfg["universe"]
    print(f"Качаю {len(syms)} символов {INTERVAL}m: {start} .. {end}")
    for sym in syms:
        path = os.path.join(OUT_DIR, f"{sym}_bybit_{INTERVAL}m_{start}_{end}.csv")
        if os.path.exists(path):
            print(f"  {sym}: уже есть, пропускаю")
            continue
        df = download_klines(sym, INTERVAL, start, end)
        df.to_csv(path, index=False)
    print("Готово.")


if __name__ == "__main__":
    main()
