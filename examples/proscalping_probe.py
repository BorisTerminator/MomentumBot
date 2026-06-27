"""ProScalping breakout probe — falsifiable test of the asymmetry hypothesis.

Hypothesis (from the ProScalping разбор): after a strong impulse + tight
consolidation, a breakout entry on volatile alts has positive *asymmetric*
expectancy net of realistic costs — i.e. many small stop-outs paid for by a fat
right tail of runners. Direction is NOT predicted (он сам: "будет импульс или нет —
не знаю"); the edge, if any, lives in R:R asymmetry + instrument volatility.

NO LOOKAHEAD — strictly enforced:
  * Signal at bar t uses only bars with index < t (level, ATR, impulse, consolidation
    are computed on a window ending at t-1; the breakout is confirmed by bar t's own
    high/low crossing a level that was fixed before t).
  * Forward MFE/MAE and the exit simulation use only bars t+1..t+H (outcome, not signal).
  * Universe was selected on a train window strictly before the test window
    (see universe.json); this probe scores only signals inside the test window.

Run:  python examples/proscalping_probe.py
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, "..")
DATA = os.path.join(ROOT, "Data")
UNIVERSE_JSON = os.path.join(ROOT, "instruments", "universe.json")
OUT_DIR = os.path.join(HERE, "probe_out")


@dataclass
class ProbeConfig:
    atr_period: int = 14
    impulse_lookback: int = 12      # бары run-up ПЕРЕД консолидацией (1ч на 5m)
    impulse_min_atr: float = 3.0    # |нетто-ход импульса| >= k*ATR (монета "в движении")
    consol_bars: int = 6            # длина консолидации (30 мин на 5m)
    consol_atr_mult: float = 1.5    # диапазон консолидации <= k*ATR (тугая база)
    stop_mult: float = 1.0          # стоп = stop_mult * высота консолидации (шире = меньше кост в R)
    horizon: int = 24               # форвардное окно замера/выхода (2ч на 5m)
    cooldown: int = 24              # бары паузы после сигнала (независимость сделок)
    fee_per_side: float = 0.00055   # Bybit taker (реалистично, не пессимизм 0.0022)
    interval: str = "5"


def to_ms(d: str) -> int:
    return int(pd.Timestamp(d, tz="UTC").timestamp() * 1000)


def load_arrays(path: str):
    df = pd.read_csv(path)
    return (df["Open time"].to_numpy(np.int64),
            df["Open"].to_numpy(float), df["High"].to_numpy(float),
            df["Low"].to_numpy(float), df["Close"].to_numpy(float))


def atr_array(high, low, close, period):
    """ATR[i] по барам до i включительно (TR-среднее). Причинно при индексации i-1."""
    n = len(close)
    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    pc = close[:-1]
    tr[1:] = np.maximum.reduce([high[1:] - low[1:],
                                np.abs(high[1:] - pc), np.abs(low[1:] - pc)])
    atr = pd.Series(tr).rolling(period, min_periods=period).mean().to_numpy()
    return atr


def detect_signals(o, h, l, c, ot, cfg: ProbeConfig):
    """Возвращает ВСЕ dict-сигналы по ряду. Причинно: на баре t — только бары <t.
    Оконная фильтрация (validate/test) — снаружи, чтобы cooldown был единым."""
    n = len(c)
    atr = atr_array(h, l, c, cfg.atr_period)
    cb, il = cfg.consol_bars, cfg.impulse_lookback
    # минимальный левый край: нужны cb (консолидация) + il (импульс) + atr_period
    lo_idx = cb + il + cfg.atr_period + 1
    sigs = []
    t = lo_idx
    while t < n:
        a = atr[t - 1]                       # ATR известен на закрытии t-1
        if not np.isfinite(a) or a <= 0:
            t += 1
            continue
        # --- консолидация: бары [t-cb, t-1] (строго до t) ---
        cw_hi = h[t - cb:t].max()
        cw_lo = l[t - cb:t].min()
        consol_rng = cw_hi - cw_lo
        if consol_rng > cfg.consol_atr_mult * a:
            t += 1
            continue
        # --- импульс: бары перед консолидацией [t-cb-il, t-cb-1] ---
        imp_end = c[t - cb - 1]
        imp_start = c[t - cb - il - 1]
        imp_move = imp_end - imp_start
        if abs(imp_move) < cfg.impulse_min_atr * a:
            t += 1
            continue
        up = imp_move > 0                    # торгуем В СТОРОНУ импульса
        R = consol_rng                       # риск = высота консолидации (стоп на "вкат")
        if R <= 0:
            t += 1
            continue
        # --- триггер пробоя на баре t (intrabar cross уровня = стоп-ордер) ---
        fired = False
        if up and h[t] > cw_hi:
            side, entry, stop = "long", cw_hi, cw_lo
            fired = True
        elif (not up) and l[t] < cw_lo:
            side, entry, stop = "short", cw_lo, cw_hi
            fired = True
        if not fired:
            t += 1
            continue
        sigs.append({
            "i": t, "side": side, "entry": float(entry), "stop": float(stop),
            "R": float(R), "atr": float(a), "ot": int(ot[t]),
        })
        t += cfg.cooldown                    # независимость сделок
    return sigs, atr


def measure(sig, h, l, c, cfg: ProbeConfig):
    """MFE/MAE (в R) и симуляция выходов по форварду t+1..t+H. Только будущее."""
    t, H = sig["i"], cfg.horizon
    j0, j1 = t + 1, min(t + 1 + H, len(c))
    if j1 <= j0:
        return None
    fh, fl, fc = h[j0:j1], l[j0:j1], c[j0:j1]
    entry = sig["entry"]
    R = sig["R"] * cfg.stop_mult                # стоп шириной stop_mult*высота консолидации
    long = sig["side"] == "long"
    stop = entry - R if long else entry + R

    if long:
        mfe = (fh.max() - entry) / R
        mae = (entry - fl.min()) / R
    else:
        mfe = (entry - fl.min()) / R
        mae = (fh.max() - entry) / R

    out = {"mfe": mfe, "mae": mae}

    # --- фикс-выходы: стоп -1R + тейк m*R (стоп проверяется ПЕРЕД тейком в баре) ---
    def fixed_exit(m):
        tgt = entry + m * R if long else entry - m * R
        for k in range(len(fc)):
            hi, lo = fh[k], fl[k]
            if long:
                if lo <= stop:
                    return -R                       # стоп
                if hi >= tgt:
                    return m * R                     # тейк
            else:
                if hi >= stop:
                    return -R
                if lo <= tgt:
                    return m * R
        return (fc[-1] - entry) if long else (entry - fc[-1])  # mark-out на горизонте

    for m in (1.0, 1.5, 2.0, 3.0):
        out[f"fix{m}"] = fixed_exit(m) / R          # P&L в R (до костов)

    # --- раннер: трейл на 1R от пика, стоп проверяется перед обновлением пика ---
    def runner():
        if long:
            stp, peak = stop, entry
            for k in range(len(fc)):
                if fl[k] <= stp:
                    return stp - entry
                peak = max(peak, fh[k])
                stp = max(stp, peak - R)
            return fc[-1] - entry
        else:
            stp, trough = stop, entry
            for k in range(len(fc)):
                if fh[k] >= stp:
                    return entry - stp
                trough = min(trough, fl[k])
                stp = min(stp, trough + R)
            return entry - fc[-1]
    out["runner"] = runner() / R

    # --- его реальная политика: стоп->безубыток после +0.5R, затем трейл 1R ---
    # (лосеры = "вкат в безубыток" ~0, а не полный -1R; раннеры бегут)
    def be_runner():
        if long:
            stp, peak, moved = stop, entry, False
            for k in range(len(fc)):
                if fl[k] <= stp:
                    return stp - entry
                peak = max(peak, fh[k])
                if not moved and peak >= entry + 0.5 * R:
                    stp, moved = entry, True
                if moved:
                    stp = max(stp, peak - R)
            return fc[-1] - entry
        else:
            stp, trough, moved = stop, entry, False
            for k in range(len(fc)):
                if fh[k] >= stp:
                    return entry - stp
                trough = min(trough, fl[k])
                if not moved and trough <= entry - 0.5 * R:
                    stp, moved = entry, True
                if moved:
                    stp = min(stp, trough + R)
            return entry - fc[-1]
    out["be_runner"] = be_runner() / R
    return out


def cost_in_R(sig, cfg: ProbeConfig, slip: float):
    """Круговой кост в единицах эффективного R: (fee+slip) на вход и выход."""
    R = sig["R"] * cfg.stop_mult
    return (cfg.fee_per_side + slip) * 2 * sig["entry"] / R


def _load_universe():
    with open(UNIVERSE_JSON) as f:
        return json.load(f)


def score_window(cfg: ProbeConfig, win_start_ms: int, win_end_ms: int, symbols=None):
    """Все сигналы в окне [win_start, win_end] по символам универсума. Причинно.
    Детект — по всему ряду (единый cooldown), затем фильтр по окну входа."""
    u = _load_universe()
    span = f"{u['train'][0]}_{u['test'][1]}"
    syms = symbols or u["universe"]
    rows = []
    for sym in syms:
        path = os.path.join(DATA, f"{sym}_bybit_{cfg.interval}m_{span}.csv")
        if not os.path.exists(path):
            continue
        ot, o, h, l, c = load_arrays(path)
        sigs, _ = detect_signals(o, h, l, c, ot, cfg)
        for s in sigs:
            if not (win_start_ms <= s["ot"] <= win_end_ms):
                continue
            m = measure(s, h, l, c, cfg)
            if m is None:
                continue
            s.update(m)
            s["symbol"] = sym
            rows.append(s)
    return pd.DataFrame(rows)


def run(cfg: ProbeConfig, slippages=(0.0005, 0.001, 0.002)):
    u = _load_universe()
    ws = to_ms(u["test"][0])
    we = to_ms(u["test"][1]) + 24 * 3600 * 1000 - 1
    df = score_window(cfg, ws, we)
    per_symbol = df["symbol"].value_counts().to_dict() if len(df) else {}
    os.makedirs(OUT_DIR, exist_ok=True)
    if len(df):
        df.to_csv(os.path.join(OUT_DIR, "signals.csv"), index=False)
    return df, cfg, slippages, per_symbol


def net_pct_series(df: pd.DataFrame, cfg: ProbeConfig, policy: str, slip: float):
    """Чистая доходность сделки в % цены (настоящий итог, безразмерный)."""
    R_eff = df["R"] * cfg.stop_mult
    gross_pct = df[policy] * R_eff / df["entry"]      # df[policy] в единицах R_eff
    return gross_pct - 2 * (cfg.fee_per_side + slip)


def sweep(slip: float = 0.001):
    """Сетка: селективность импульса × ширина стопа. Чистый %/сделку (be_runner+runner)."""
    print("\n" + "=" * 78)
    print(f"СЕТКА РОБАСТНОСТИ — чистый %/сделку, slip={slip*100:.2f}%")
    print("=" * 78)
    print(f"{'imp_atr':>8}{'stop_mult':>10}{'policy':>11}{'n':>6}"
          f"{'net%/trade':>12}{'winrate':>9}{'sum%':>9}")
    for imp in (3.0, 5.0, 7.0):
        for sm in (1.0, 2.0, 3.0):
            cfg = ProbeConfig(impulse_min_atr=imp, stop_mult=sm)
            df, _, _, _ = run(cfg)
            if not len(df):
                continue
            for pol in ("runner", "be_runner"):
                npct = net_pct_series(df, cfg, pol, slip)
                print(f"{imp:>8.0f}{sm:>10.0f}{pol:>11}{len(df):>6}"
                      f"{npct.mean()*100:>11.3f}%{(npct>0).mean()*100:>8.1f}%"
                      f"{npct.sum()*100:>8.1f}")


def report(df: pd.DataFrame, cfg: ProbeConfig, slippages, per_symbol):
    print("=" * 78)
    print("PROSCALPING BREAKOUT PROBE — held-out test window")
    print("=" * 78)
    print(f"config: {asdict(cfg)}")
    print(f"\nВсего сигналов: {len(df)}")
    if not len(df):
        print("Сигналов нет — ослабь пороги (impulse_min_atr / consol_atr_mult).")
        return
    print("по монетам:", {k: v for k, v in per_symbol.items() if v})
    print("long/short:", df["side"].value_counts().to_dict())

    print("\n--- MFE/MAE (в R, форвардное окно) ---")
    for col in ("mfe", "mae"):
        s = df[col]
        print(f"  {col}: median={s.median():.2f}  mean={s.mean():.2f}  "
              f"p90={s.quantile(.9):.2f}  p10={s.quantile(.1):.2f}  max={s.max():.2f}")
    # доля раннеров: MFE >= 3R
    print(f"  доля сделок с MFE>=2R: {(df['mfe']>=2).mean()*100:.1f}%   "
          f"MFE>=3R: {(df['mfe']>=3).mean()*100:.1f}%   MFE>=5R: {(df['mfe']>=5).mean()*100:.1f}%")

    print("\n--- Матожидание/сделку в R, NET костов (стоп = -1R) ---")
    print("Кост зависит от slippage; ниже строки на разный slip.")
    policies = ["fix1.0", "fix1.5", "fix2.0", "fix3.0", "runner", "be_runner"]
    for slip in slippages:
        cost = df.apply(lambda s: cost_in_R(s, cfg, slip), axis=1)
        print(f"\n  slip={slip*100:.2f}%  (средний круговой кост = {cost.mean():.2f} R)")
        hdr = "    policy      E[R]/trade   net%/trade   winrate   sumR(net)   PF"
        print(hdr)
        for p in policies:
            net = df[p] - cost
            npct = net_pct_series(df, cfg, p, slip)
            wr = (net > 0).mean() * 100
            wins = net[net > 0].sum()
            losses = -net[net < 0].sum()
            pf = wins / losses if losses > 0 else float("inf")
            print(f"    {p:<10}  {net.mean():>9.3f}   {npct.mean()*100:>9.3f}%   "
                  f"{wr:>6.1f}%   {net.sum():>9.1f}   {pf:>5.2f}")

    # long/short разрез для лучшей политики на среднем slip
    mid = sorted(slippages)[len(slippages) // 2]
    cost = df.apply(lambda s: cost_in_R(s, cfg, mid), axis=1)
    print(f"\n--- long/short разрез (be_runner, slip={mid*100:.2f}%) ---")
    for side in ("long", "short"):
        m = df["side"] == side
        net = (df["be_runner"] - cost)[m]
        if m.sum():
            print(f"    {side:<6} n={m.sum():<4} E[R]={net.mean():>7.3f}  "
                  f"winrate={ (net>0).mean()*100:>5.1f}%  sumR={net.sum():>8.1f}")

    _plots(df)
    _verdict(df, cfg, slippages)


def _plots(df: pd.DataFrame):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"\n[plots skipped: {e}]")
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].hist(df["mfe"].clip(upper=10), bins=50, color="#2a9d8f")
    ax[0].set_title("MFE распределение (в R, clip 10)"); ax[0].axvline(1, color="k", ls="--")
    ax[1].hist(df["mae"].clip(upper=5), bins=50, color="#e76f51")
    ax[1].set_title("MAE распределение (в R, clip 5)"); ax[1].axvline(1, color="k", ls="--")
    fig.tight_layout()
    p = os.path.join(OUT_DIR, "mfe_mae_hist.png")
    fig.savefig(p, dpi=110)
    print(f"\n[график: {p}]")


def _verdict(df, cfg, slippages):
    print("\n" + "=" * 78)
    print("ВЕРДИКТ ГЕЙТА")
    print("=" * 78)
    slip = max(slippages)  # самый честный/пессимистичный slip
    cost = df.apply(lambda s: cost_in_R(s, cfg, slip), axis=1)
    best = None
    for p in ["fix1.0", "fix1.5", "fix2.0", "fix3.0", "runner", "be_runner"]:
        net = (df[p] - cost)
        if best is None or net.mean() > best[1]:
            best = (p, net.mean(), net.sum())
    p, e, tot = best
    fat_tail = (df["mfe"] >= 3).mean()
    print(f"при slip={slip*100:.2f}%: лучшая политика '{p}', E[R]/сделку={e:.3f}, "
          f"сумма={tot:.1f}R на {len(df)} сделок")
    print(f"жирный хвост MFE>=3R: {fat_tail*100:.1f}% сделок")
    if e > 0.05:
        print("=> PASS: положительное матожидание net костов даже на пессимистичном slip.")
    elif e > 0:
        print("=> МАРГИНАЛЬНО: чуть выше нуля; хрупко к костам/slip. Нужен фильтр/селективность.")
    else:
        print("=> FAIL: эдж не перекрывает косты (как Шаг 6). Механического пробоя мало.")


if __name__ == "__main__":
    df, cfg, slippages, per_symbol = run(ProbeConfig())
    report(df, cfg, slippages, per_symbol)
    sweep(slip=0.001)
