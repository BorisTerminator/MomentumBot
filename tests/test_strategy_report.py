"""Отчётность по сделкам в процентах gross/net (Спек №4, §9.1)."""
from engine.orders import Trade, Side
from engine.strategy.report import gross_pct, net_pct, summarize


def _trade(side, entry, exit_, qty, fees):
    # как в движке: Trade.pnl — по ЦЕНЕ, без комиссий; комиссии отдельно в fees
    sign = 1.0 if side == Side.BUY else -1.0
    pnl = (exit_ - entry) * qty * sign
    return Trade(side=side, qty=qty, entry_time=0, entry_price=entry,
                 exit_time=1, exit_price=exit_, fees=fees, pnl=pnl, mae=0.0, mfe=0.0)


def test_gross_and_net_pct_long():
    t = _trade(Side.BUY, 100.0, 102.0, 10.0, fees=0.5)
    assert abs(gross_pct(t) - 2.0) < 1e-9          # (102-100)/100 = 2%
    assert abs(net_pct(t) - 1.95) < 1e-9           # (19.5)/(1000) = 1.95%


def test_gross_pct_short_is_positive_when_price_falls():
    t = _trade(Side.SELL, 100.0, 98.0, 10.0, fees=0.0)
    assert abs(gross_pct(t) - 2.0) < 1e-9          # шорт + падение цены = +2%


def test_summary_cost_is_gross_minus_net():
    trades = [_trade(Side.BUY, 100.0, 102.0, 10.0, 0.5),
              _trade(Side.SELL, 100.0, 101.0, 10.0, 0.3)]   # шорт в минус
    s = summarize(trades)
    assert s["n"] == 2 and s["wins"] == 1
    assert abs(s["cost_pct_sum"] - (s["gross_pct_sum"] - s["net_pct_sum"])) < 1e-9
    assert s["cost_pct_sum"] > 0                    # косты всегда съедают
    assert s["pnl"] < s["gross_pnl"]               # net (после комиссий) ниже gross


def test_summary_empty():
    s = summarize([])
    assert s["n"] == 0 and s["profit_factor"] == 0.0
