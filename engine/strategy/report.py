"""Отчётность по сделкам: доходность в процентах gross/net (Спек №4, §9.1).

ВНИМАНИЕ к семантике движка: `Trade.pnl` — это PnL по ЦЕНЕ, БЕЗ комиссий; комиссии
лежат отдельно в `Trade.fees`. Поэтому чистый деньги-результат = `pnl - fees`.

gross_pct — процент движения цены (без костов).
net_pct   — процент после костов (вычитаем `fees`; слиппедж уже зашит в фактические
            цены fill market-выходов).
"""
from engine.orders import Side


def net_pnl(t) -> float:
    return t.pnl - t.fees


def gross_pct(t) -> float:
    sign = 1.0 if t.side == Side.BUY else -1.0
    return (t.exit_price - t.entry_price) / t.entry_price * 100.0 * sign


def net_pct(t) -> float:
    notional = t.entry_price * t.qty
    return net_pnl(t) / notional * 100.0 if notional else 0.0


def summarize(trades: list) -> dict:
    n = len(trades)
    if n == 0:
        return {"n": 0, "wins": 0, "win_rate": 0.0, "pnl": 0.0, "gross_pnl": 0.0,
                "gross_pct_sum": 0.0, "net_pct_sum": 0.0, "cost_pct_sum": 0.0,
                "profit_factor": 0.0, "fees": 0.0, "max_dd": 0.0}
    nets = [net_pnl(t) for t in trades]            # деньги после костов
    wins = sum(1 for x in nets if x > 0)
    gross = sum(gross_pct(t) for t in trades)
    net = sum(net_pct(t) for t in trades)
    gains = sum(x for x in nets if x > 0)
    losses = -sum(x for x in nets if x < 0)
    cum = peak = max_dd = 0.0                       # просадка по кривой net-PnL
    for x in nets:
        cum += x
        peak = max(peak, cum)
        max_dd = min(max_dd, cum - peak)
    return {
        "n": n,
        "wins": wins,
        "win_rate": wins / n * 100.0,
        "pnl": sum(nets),                          # net (после комиссий) — реальные деньги
        "gross_pnl": sum(t.pnl for t in trades),   # по цене, без комиссий
        "fees": sum(t.fees for t in trades),
        "gross_pct_sum": gross,
        "net_pct_sum": net,
        "cost_pct_sum": gross - net,               # сколько съели косты (в проц. пунктах)
        "profit_factor": gains / losses if losses > 0 else float("inf"),
        "max_dd": max_dd,
    }
