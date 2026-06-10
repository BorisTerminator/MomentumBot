"""FeatureExtractor — двухскоростное причинное извлечение стационарного вектора
признаков из (MarketState, LevelView). Спек №3.

Линейка (EMA/ATR-история) двигается на 5m-закрытии (`_commit`); показания
пересчитываются каждую минуту (`_emit`) по `forming_5m` + `price`.
"""

from collections import deque

import numpy as np

from engine.levels.indicators import atr, volume_sma
from engine.levels.types import FormationType
from engine.orders import Side
from .config import FeatureConfig
from .indicators import rsi, ema_update

_BAR_MS = 300_000


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class FeatureExtractor:
    def __init__(self, cfg: FeatureConfig | None = None):
        self.cfg = cfg or FeatureConfig()
        c = self.cfg

        # --- имена признаков (порядок фиксирован) ---
        self._stack_names = (
            ["rsi_c"]
            + [f"ret_{h}" for h in c.ret_horizons]
            + ["slope", "rvol",
               "wall_dist", "corridor_pos",
               "pos_side", "pos_upnl_atr", "pos_bars"]
        )
        if c.include_exposure:
            self._stack_names.append("pos_exposure")
        self._single_names = [
            "vol_trend", "atr_pct", "atr_expand",
            "wall_str", "reach_up", "reach_dn", "echo_up", "echo_dn",
            "ch_slope", "ch_width", "ch_pos", "ch_flag",
        ]

        names = []
        for lag in range(c.stack_n):
            suffix = "" if lag == 0 else f"@t-{lag}"
            names.extend(n + suffix for n in self._stack_names)
        names.extend(self._single_names)
        self.names = names
        self.dim = len(names)

        self.warmup_bars = max(max(c.ret_horizons) + 1, c.rsi_period + 1,
                               c.atr_period + 1, c.vol_sma_long)

        # --- рекуррентное состояние линейки ---
        self._ema_fast = None
        self._ema_slow = None
        self._atr_hist = deque(maxlen=c.atr_sma_period)
        self._stack_hist = deque(maxlen=max(0, c.stack_n - 1))
        self._last_stack = None

        # --- состояние якоря эхолокации (Спек №3.1) ---
        self._anchor = None          # None = режим поиска (a = текущая цена)
        self._net_sign = 0           # знак нетто-позиции на прошлом тике
        self._corridor_target = None  # цена стены-цели corridor_pos (для viz)

    # ------------------------------------------------------------------ public
    def update(self, state, view):
        if state.new_5m_closed and state.closed_5m:
            self._commit(state.closed_5m)
            if self._last_stack is not None:
                self._stack_hist.appendleft(self._last_stack)
        if len(state.closed_5m) < self.warmup_bars:
            return None
        return self._emit(state, view)

    # ------------------------------------------------------------------ anchor
    @property
    def anchor(self):
        return self._anchor

    def reset(self):
        """Принудительный сброс якоря в режим поиска (вызывать на выходе из сделки)."""
        self._anchor = None
        self._net_sign = 0
        self._corridor_target = None

    def debug_overlays(self):
        """Оверлеи для реплея: якорь (⚓) + стена-цель corridor_pos. Пусто в поиске."""
        if self._anchor is None:
            return []
        ov = [{"kind": "hline", "panel": "price", "y": self._anchor,
               "label": "⚓ ЯКОРЬ", "style": "anchor"}]
        if self._corridor_target is not None:
            ov.append({"kind": "hline", "panel": "price", "y": self._corridor_target,
                       "label": "СТЕНА", "style": "corridor"})
        return ov

    def _update_anchor(self, positions):
        positions = positions or []
        net = sum((1.0 if pos.side == Side.BUY else -1.0) * pos.qty
                  for pos in positions)
        cur = 1 if net > 0 else (-1 if net < 0 else 0)
        if cur == 0:
            self._anchor = None
        elif self._net_sign == 0 or cur != self._net_sign:
            first = min(positions, key=lambda pos: pos.entry_time)
            self._anchor = first.entry_price
        # cur == self._net_sign (добор/удержание) → якорь не трогаем
        self._net_sign = cur

    # ---------------------------------------------------------------- internal
    def _commit(self, closed_5m):
        c = self.cfg
        close = closed_5m[-1].close
        if self._ema_fast is None:
            self._ema_fast = close
            self._ema_slow = close
        else:
            self._ema_fast = ema_update(self._ema_fast, close, c.ema_fast)
            self._ema_slow = ema_update(self._ema_slow, close, c.ema_slow)
        self._atr_hist.append(atr(closed_5m, c.atr_period))

    def _emit(self, state, view):
        cfg = self.cfg
        p = state.price
        closed = state.closed_5m
        atr_v = atr(closed, cfg.atr_period)
        atr_div = atr_v if atr_v > 0 else float("inf")     # ATR=0 -> ratios -> 0
        c0 = closed[-1].close

        feat = {}
        self._update_anchor(state.positions)

        # --- Блок A: моментум / тренд (LIVE) ---
        closes_live = [b.close for b in closed] + [p]
        feat["rsi_c"] = (rsi(closes_live, cfg.rsi_period) - 50.0) / 50.0
        C = cfg.ret_clamp_atr
        for h in cfg.ret_horizons:
            ref = closed[-h].close if h <= len(closed) else closed[0].close
            feat[f"ret_{h}"] = _clamp((p - ref) / atr_div, -C, C) / C
        ema_f = ema_update(self._ema_fast, p, cfg.ema_fast)
        ema_s = ema_update(self._ema_slow, p, cfg.ema_slow)
        feat["slope"] = _clamp((ema_f - ema_s) / atr_div, -C, C) / C

        # --- Блок B: объём ---
        forming = state.forming_5m
        if forming is not None and forming.volume > 0:
            minutes = (state.now - forming.open_time) / 60_000 + 1
            vol_proj = forming.volume * 5 / minutes if minutes > 0 else forming.volume
        else:
            vol_proj = closed[-1].volume
        vsma = volume_sma(closed, cfg.vol_sma_period)
        R = cfg.rvol_clamp
        feat["rvol"] = _clamp(vol_proj / vsma, 0, R) / R if vsma > 0 else 0.0
        vss = volume_sma(closed, cfg.vol_sma_short)
        vsl = volume_sma(closed, cfg.vol_sma_long)
        feat["vol_trend"] = _clamp(vss / vsl, 0, 2) / 2 if vsl > 0 else 0.0

        # --- Блок C: режим волатильности (COMMITTED) ---
        feat["atr_pct"] = _clamp(100 * atr_v / c0, 0, 5) / 5 if c0 > 0 else 0.0
        if self._atr_hist:
            mean_atr = sum(self._atr_hist) / len(self._atr_hist)
            feat["atr_expand"] = _clamp(atr_v / mean_atr - 1, -1, 1) if mean_atr > 0 else 0.0
        else:
            feat["atr_expand"] = 0.0

        # --- Блок D′: эхолокация уровней (Спек №3.1) ---
        a = self._anchor if self._anchor is not None else p
        levels = list(view.levels) if view is not None and view.levels else []
        max_str = max((lv.strength for lv in levels), default=0.0)

        def s_norm(lv):
            return lv.strength / max_str if (lv is not None and max_str > 0) else 0.0

        ups = sorted((lv for lv in levels if lv.price > a), key=lambda lv: lv.price)
        dns = sorted((lv for lv in levels if lv.price < a), key=lambda lv: -lv.price)
        U1 = ups[0] if ups else None        # ближайшая сверху
        D1 = dns[0] if dns else None        # ближайшая снизу
        Uf = ups[-1] if ups else None       # дальняя сверху
        Df = dns[-1] if dns else None       # дальняя снизу

        W = cfg.wall_dist_clamp_pct
        Rp = cfg.reach_clamp_pct
        Ec = cfg.echo_clamp
        Cc = cfg.corridor_clamp
        K = cfg.corridor_atr_k

        # D1 wall_dist / D2 wall_str — 2 кандидата, ближайший по модулю
        s_up = (1.0 - a / U1.price) if U1 is not None else None
        s_dn = (1.0 - a / D1.price) if D1 is not None else None
        cands = [(s, lv) for s, lv in ((s_up, U1), (s_dn, D1)) if s is not None]
        if cands:
            s_star, near_lv = min(cands, key=lambda t: abs(t[0]))
        else:
            s_star, near_lv = 0.0, None
        feat["wall_dist"] = _clamp(s_star, -W, W) / W
        feat["wall_str"] = s_norm(near_lv)

        # D3/D4 reach — дистанция до дальней стены каждой стороны
        feat["reach_up"] = _clamp(abs(1.0 - a / Uf.price), 0.0, Rp) / Rp if Uf else 0.0
        feat["reach_dn"] = _clamp(abs(1.0 - a / Df.price), 0.0, Rp) / Rp if Df else 0.0

        # D5/D6 echo — суммарная сила, взвешенная по ATR-дистанции
        def _echo(side, sign):
            if atr_v <= 0 or not side:
                return 0.0
            tot = sum(s_norm(lv) / (1.0 + sign * (lv.price - a) / atr_v) for lv in side)
            return _clamp(tot, 0.0, Ec) / Ec
        feat["echo_up"] = _echo(ups, 1.0)
        feat["echo_dn"] = _echo(dns, -1.0)

        # D7 corridor_pos — свежий прогресс текущей цены p от якоря к брекет-стене
        d = p - a
        target = None
        if d > 0:
            if U1 is not None:
                denom, target = U1.price - a, U1.price
            else:
                denom = K * atr_v
            feat["corridor_pos"] = _clamp(d / denom, 0.0, Cc) if denom > 0 else 0.0
        elif d < 0:
            if D1 is not None:
                denom, target = a - D1.price, D1.price
            else:
                denom = K * atr_v
            feat["corridor_pos"] = _clamp(d / denom, -Cc, 0.0) if denom > 0 else 0.0
        else:
            feat["corridor_pos"] = 0.0
        self._corridor_target = target

        # --- Блок E: канал (LIVE) ---
        Cd = cfg.dist_clamp_atr
        ch = view.channel if view is not None else None
        if ch is None or ch.type == FormationType.NONE:
            feat["ch_slope"] = 0.0
            feat["ch_width"] = 0.0
            feat["ch_pos"] = 0.5
            feat["ch_flag"] = 0.0
        else:
            now = state.now
            lines = [ln for ln in (ch.support, ch.resistance) if ln is not None]
            slopes = [(ln.p1 - ln.p0) / (ln.t1 - ln.t0) for ln in lines if ln.t1 != ln.t0]
            slope_mid = sum(slopes) / len(slopes) if slopes else 0.0
            feat["ch_slope"] = _clamp(slope_mid * _BAR_MS / atr_div, -1, 1)
            if ch.support is not None and ch.resistance is not None:
                sup_t = ch.support.value_at(now)
                res_t = ch.resistance.value_at(now)
                width = res_t - sup_t
                feat["ch_width"] = _clamp(width / atr_div, 0, Cd) / Cd
                feat["ch_pos"] = _clamp((p - sup_t) / width, 0, 1) if width != 0 else 0.5
            else:
                feat["ch_width"] = 0.0
                feat["ch_pos"] = 0.5
            feat["ch_flag"] = 1.0

        # --- Блок F: состояние позиции (LIVE) ---
        positions = state.positions or []
        if not positions:
            feat["pos_side"] = 0.0
            feat["pos_upnl_atr"] = 0.0
            feat["pos_bars"] = 0.0
            if cfg.include_exposure:
                feat["pos_exposure"] = 0.0
        else:
            net_qty = sum((1.0 if pos.side == Side.BUY else -1.0) * pos.qty
                          for pos in positions)
            sign = 1.0 if net_qty > 0 else (-1.0 if net_qty < 0 else 0.0)
            tot_qty = sum(pos.qty for pos in positions)
            entry = (sum(pos.qty * pos.entry_price for pos in positions) / tot_qty
                     if tot_qty > 0 else 0.0)
            entry_time = min(pos.entry_time for pos in positions)
            U = cfg.upnl_clamp_atr
            feat["pos_side"] = sign
            feat["pos_upnl_atr"] = _clamp((p - entry) * sign / atr_div, -U, U) / U
            feat["pos_bars"] = _clamp((state.now - entry_time) / _BAR_MS / cfg.pos_bars_cap,
                                      0, 1)
            if cfg.include_exposure:
                X = cfg.exposure_clamp
                eq = state.equity
                expo = abs(net_qty) * p / eq if eq > 0 else 0.0
                feat["pos_exposure"] = _clamp(expo, 0, X) / X

        # --- сборка вектора со стекингом ---
        cur_stack = [feat[n] for n in self._stack_names]
        self._last_stack = cur_stack
        frames = [cur_stack] + list(self._stack_hist)
        while len(frames) < cfg.stack_n:
            frames.append(frames[-1])               # edge padding самым ранним
        frames = frames[:cfg.stack_n]
        single = [feat[n] for n in self._single_names]
        flat = [v for frame in frames for v in frame] + single
        return np.array(flat, dtype=float)
