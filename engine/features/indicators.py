"""Причинные индикаторы для признаков (ATR и volume_sma переиспользуем из
`engine/levels/indicators.py`). Считают только по переданному прошлому."""


def rsi(closes, period=14):
    """RSI по последним `period` приращениям списка `closes` (простое среднее).

    Возвращает значение в [0, 100]. При недостатке данных или отсутствии движения
    возвращает нейтральные 50.0.
    """
    if len(closes) < period + 1:
        return 50.0
    deltas = [closes[i] - closes[i - 1] for i in range(len(closes) - period, len(closes))]
    gains = sum(d for d in deltas if d > 0)
    losses = sum(-d for d in deltas if d < 0)
    avg_gain = gains / period
    avg_loss = losses / period
    if avg_loss == 0 and avg_gain == 0:
        return 50.0
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def ema_update(prev_ema, price, period):
    """Один рекуррентный шаг EMA: prev + alpha*(price - prev), alpha = 2/(period+1)."""
    alpha = 2.0 / (period + 1)
    return prev_ema + alpha * (price - prev_ema)
