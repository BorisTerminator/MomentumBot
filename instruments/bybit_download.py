"""Качалка исторических свечей с Bybit v5 (публичный API, ключи не нужны).

Вынесено из collect_bybit.ipynb в переиспользуемый модуль для исследований.
Возвращает DataFrame в Binance-совместимом формате (его ест engine.loader.load_1m).

Эндпоинт: GET /v5/market/kline — до 1000 свечей за запрос, пагинация автоматом.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

import pandas as pd
import requests

BASE_KLINE = "https://api.bybit.com/v5/market/kline"
BASE_TICK = "https://api.bybit.com/v5/market/tickers"
LIMIT = 1000


def to_ms(date_str: str) -> int:
    return int(datetime.strptime(date_str, "%Y-%m-%d")
               .replace(tzinfo=timezone.utc).timestamp() * 1000)


def linear_usdt_tickers() -> list[dict]:
    """Все линейные USDT-перпы со снапшотом 24h-статистики."""
    r = requests.get(BASE_TICK, params={"category": "linear"}, timeout=15).json()
    if r["retCode"] != 0:
        raise RuntimeError(f"Bybit tickers error: {r.get('retMsg')}")
    return [x for x in r["result"]["list"] if x["symbol"].endswith("USDT")]


def _get_page(symbol: str, interval: str, start_ms: int, end_ms: int,
              category: str) -> list:
    retries = 0
    while True:
        try:
            resp = requests.get(BASE_KLINE, params={
                "category": category, "symbol": symbol, "interval": interval,
                "start": start_ms, "end": end_ms, "limit": LIMIT,
            }, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            if data["retCode"] != 0:
                msg = data.get("retMsg", "")
                if data["retCode"] == 10006 or "rate limit" in msg.lower():
                    time.sleep(5)
                    continue
                retries += 1
                if retries > 3:
                    raise RuntimeError(f"Bybit error {symbol}: {msg}")
                time.sleep(2)
                continue
            return data["result"]["list"]
        except requests.exceptions.RequestException as e:
            retries += 1
            if retries > 3:
                raise RuntimeError(f"Network error {symbol}: {e}")
            time.sleep(2)


def download_klines(symbol: str, interval: str, start_date: str, end_date: str,
                    category: str = "linear", quiet: bool = False) -> pd.DataFrame:
    """Скачивает [start_date, end_date] (вкл. конец дня) и возвращает Binance-формат.

    interval: '1','3','5','15',... минут (или 'D','W','M').
    """
    start_ms = to_ms(start_date)
    end_ms = to_ms(end_date) + 24 * 3600 * 1000 - 1
    interval_ms = int(interval) * 60 * 1000 if interval.isdigit() else None

    all_rows = []
    cursor = start_ms
    while cursor < end_ms:
        page_end = (min(cursor + LIMIT * interval_ms - 1, end_ms)
                    if interval_ms else end_ms)
        rows = _get_page(symbol, interval, cursor, page_end, category)
        if not rows:
            if interval_ms is None:
                break
            cursor = page_end + 1
            continue
        all_rows.extend(rows)
        if interval_ms is None:
            break
        cursor = page_end + 1

    if not all_rows:
        return pd.DataFrame(columns=["Open time", "Open", "High", "Low", "Close",
                                     "Volume", "Close Time", "Quote Asset Volume"])

    df = pd.DataFrame(all_rows, columns=[
        "Open time", "Open", "High", "Low", "Close", "Volume", "Quote Asset Volume"])
    df["Open time"] = df["Open time"].astype("int64")
    for c in ["Open", "High", "Low", "Close", "Volume", "Quote Asset Volume"]:
        df[c] = df[c].astype(float)
    step = interval_ms if interval_ms else 0
    df["Close Time"] = df["Open time"] + step - 1
    df = (df[["Open time", "Open", "High", "Low", "Close", "Volume",
              "Close Time", "Quote Asset Volume"]]
          .sort_values("Open time").drop_duplicates("Open time")
          .reset_index(drop=True))
    df = df[(df["Open time"] >= start_ms) & (df["Open time"] <= end_ms)]
    if not quiet:
        a = pd.to_datetime(df["Open time"].iloc[0], unit="ms", utc=True)
        b = pd.to_datetime(df["Open time"].iloc[-1], unit="ms", utc=True)
        print(f"  {symbol} {interval}: {len(df)} bars, {a:%Y-%m-%d} -> {b:%Y-%m-%d}")
    return df


if __name__ == "__main__":
    import sys
    sym = sys.argv[1] if len(sys.argv) > 1 else "DOGEUSDT"
    iv = sys.argv[2] if len(sys.argv) > 2 else "5"
    df = download_klines(sym, iv, "2026-05-01", "2026-05-07")
    print(df.tail())
