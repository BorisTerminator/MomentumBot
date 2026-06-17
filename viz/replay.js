// Replay visualizer: loads a run JSON, renders frames[i] with Plotly,
// navigates with arrow keys. All frames live in memory.
'use strict';

let DOC = null;        // full document {meta, bars_5m, frames, trades?}
let IDX = 0;           // current frame index
let CLOSE_IDX = [];    // frame indices where is_close === true (for ↑/↓ jumps)
let TRADES = [];       // optional list of trades (entry_i/exit_i/side/pct/...)
let YZOOM = 1.0;       // vertical zoom factor (price axis); 1 = fit candles

const $ = (id) => document.getElementById(id);

function fmtTime(ms) {
  if (ms === null || ms === undefined) return '—';
  const d = new Date(ms);
  const p = (n) => String(n).padStart(2, '0');
  return `${d.getUTCFullYear()}-${p(d.getUTCMonth() + 1)}-${p(d.getUTCDate())} `
    + `${p(d.getUTCHours())}:${p(d.getUTCMinutes())} UTC`;
}

function dashOf(style) {           // Plotly dash names
  return style && style.dash ? style.dash : 'solid';
}
function styleOf(style) {
  // Accept either a named style (string -> meta.styles) or an inline object
  // {color,width,opacity,dash}.
  const s = (style && typeof style === 'object')
    ? style
    : ((DOC.meta.styles || {})[style] || {});
  return {
    color: s.color || '#8b949e', width: s.width || 1.5, dash: dashOf(s),
    opacity: s.opacity,
  };
}

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

// Pure: from a frame index, jump n closed-bars forward (n>0) or back (n<0).
function jumpToClose(idx, n) {
  if (CLOSE_IDX.length === 0) return clamp(idx + n * 5, 0, DOC.frames.length - 1);
  // position of the last close at or before idx
  let pos = 0;
  while (pos < CLOSE_IDX.length && CLOSE_IDX[pos] <= idx) pos++;
  pos = clamp(pos - 1 + n, 0, CLOSE_IDX.length - 1);
  return CLOSE_IDX[pos];
}

function loadDoc(doc) {
  DOC = doc;
  IDX = 0;
  CLOSE_IDX = doc.frames.filter(f => f.is_close).map(f => f.i);
  TRADES = (doc.trades || []).filter(t => t.entry_i != null)
    .sort((a, b) => a.entry_i - b.entry_i);
  $('meta-label').textContent =
    `${doc.meta.symbol} · ${doc.frames.length} кадров`
    + (TRADES.length ? ` · ${TRADES.length} сделок` : '');
  render();
}

// Pure: index of the next (dir>0) / previous (dir<0) trade entry relative to idx.
function jumpToTrade(idx, dir) {
  if (TRADES.length === 0) return idx;
  if (dir > 0) {
    const t = TRADES.find(tr => tr.entry_i > idx);
    return t ? t.entry_i : idx;
  }
  let prev = null;
  for (const tr of TRADES) { if (tr.entry_i < idx) prev = tr; else break; }
  return prev ? prev.entry_i : idx;
}

// The trade whose [entry_i, exit_i] window contains idx, or null.
function tradeAt(idx) {
  for (const tr of TRADES) {
    if (idx >= tr.entry_i && idx <= (tr.exit_i ?? tr.entry_i)) return tr;
  }
  return null;
}

function visibleBars(frame) {
  const window = DOC.meta.window || 120;
  const start = Math.max(0, frame.n_closed - window);
  const closed = DOC.bars_5m.slice(start, frame.n_closed);
  return { start, closed };
}

// Map a bar time (ms) to the chart's numeric X (absolute bar index).
function timeToX(t) {
  const bars = DOC.bars_5m;
  if (bars.length === 0) return 0;
  if (t <= bars[0].t) return 0;
  for (let k = 0; k < bars.length - 1; k++) {
    if (t >= bars[k].t && t <= bars[k + 1].t) {
      return k + (t - bars[k].t) / (bars[k + 1].t - bars[k].t);
    }
  }
  // beyond the last closed bar: extrapolate at the trailing bar spacing
  const last = bars.length - 1;
  const span = bars.length > 1 ? bars[last].t - bars[last - 1].t : 300000;
  return last + (t - bars[last].t) / span;
}

// Y-range from the visible candles only (+ forming), so a steep channel
// polyline can never blow out the scale — it just gets clipped. YZOOM lets
// the user tighten/loosen around the mid-price.
function priceRange(closed, forming) {
  let lo = Infinity, hi = -Infinity;
  for (const b of closed) { if (b.l < lo) lo = b.l; if (b.h > hi) hi = b.h; }
  if (forming) { if (forming.l < lo) lo = forming.l; if (forming.h > hi) hi = forming.h; }
  if (!isFinite(lo) || !isFinite(hi)) return null;
  const mid = (lo + hi) / 2;
  let half = (hi - lo) / 2;
  if (half <= 0) half = (mid !== 0 ? Math.abs(mid) * 0.005 : 1);
  half *= YZOOM * 1.08;                 // 8% breathing room
  return [mid - half, mid + half];
}

function render() {
  const f = DOC.frames[IDX];
  const { start, closed } = visibleBars(f);

  const up = styleOf('candle_up').color;
  const down = styleOf('candle_down').color;

  // closed candles: numeric x = absolute bar index
  const xs = closed.map((_, k) => start + k);
  const closedTrace = {
    type: 'candlestick', x: xs,
    open: closed.map(b => b.o), high: closed.map(b => b.h),
    low: closed.map(b => b.l), close: closed.map(b => b.c),
    increasing: { line: { color: up } }, decreasing: { line: { color: down } },
    name: '5m', xaxis: 'x', yaxis: 'y', showlegend: false,
  };
  const traces = [closedTrace];

  // forming bar (dashed outline style)
  if (f.forming) {
    const fc = styleOf('forming').color;
    traces.push({
      type: 'candlestick', x: [f.n_closed],
      open: [f.forming.o], high: [f.forming.h],
      low: [f.forming.l], close: [f.forming.c],
      increasing: { line: { color: fc } }, decreasing: { line: { color: fc } },
      name: 'forming', xaxis: 'x', yaxis: 'y', showlegend: false,
    });
  }

  // volume sub-panel (role: series) sourced from bars_5m[].v
  const hasVol = (DOC.meta.panels || []).some(p => p.id === 'volume');
  if (hasVol) {
    traces.push({
      type: 'bar', x: xs, y: closed.map(b => b.v),
      marker: { color: '#30363d' }, xaxis: 'x', yaxis: 'y2', showlegend: false,
    });
  }

  // overlays
  const shapes = [];
  const annotations = [];
  const markerX = [], markerY = [], markerSym = [], markerColor = [];
  for (const o of f.overlays) {
    if (o.kind === 'hline') {
      const st = styleOf(o.style);
      const op = (o.opacity !== undefined) ? o.opacity
        : (st.opacity !== undefined ? st.opacity : 1);
      shapes.push({
        type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: o.y, y1: o.y,
        line: { color: st.color, width: st.width, dash: st.dash }, opacity: op,
      });
      annotations.push({
        xref: 'paper', x: 1, yref: 'y', y: o.y, xanchor: 'right',
        text: o.label || '', showarrow: false, opacity: op,
        font: { color: st.color, size: 11 }, bgcolor: '#0e1116',
      });
    } else if (o.kind === 'band') {
      const st = styleOf(o.style);
      shapes.push({
        type: 'rect', xref: 'paper', x0: 0, x1: 1, yref: 'y',
        y0: o.y0, y1: o.y1, line: { width: 0 },
        fillcolor: st.color, opacity: 0.12,
      });
    } else if (o.kind === 'marker') {
      const st = styleOf(o.style);
      markerX.push(o.x); markerY.push(o.y);
      markerSym.push(o.shape || 'circle'); markerColor.push(st.color);
    } else if (o.kind === 'polyline') {
      const st = styleOf(o.style);
      traces.push({
        type: 'scatter', mode: 'lines',
        x: o.points.map(p => timeToX(p[0])),
        y: o.points.map(p => p[1]),
        line: { color: st.color, width: st.width, dash: st.dash },
        xaxis: 'x', yaxis: 'y', showlegend: false,
      });
    }
  }
  // статические маркеры сделок (entry/exit): хранятся один раз на документ, без
  // раздувания кадров; показываем только видимые и уже произошедшие (x <= n_closed)
  if (DOC.markers) {
    for (const o of DOC.markers) {
      if (o.x < start || o.x > f.n_closed) continue;
      const st = styleOf(o.style);
      markerX.push(o.x); markerY.push(o.y);
      markerSym.push(o.shape || 'circle'); markerColor.push(st.color);
    }
  }
  if (markerX.length) {
    traces.push({
      type: 'scatter', mode: 'markers', x: markerX, y: markerY,
      marker: { symbol: markerSym, color: markerColor, size: 11 },
      xaxis: 'x', yaxis: 'y', showlegend: false,
    });
  }

  const layout = {
    paper_bgcolor: '#0e1116', plot_bgcolor: '#0e1116',
    font: { color: '#8b949e' }, margin: { l: 60, r: 90, t: 8, b: 24 },
    xaxis: {
      range: [f.n_closed - (DOC.meta.window || 120), f.n_closed + 1],
      gridcolor: '#1c2128', rangeslider: { visible: false },
    },
    yaxis: { domain: hasVol ? [0.26, 1] : [0, 1], gridcolor: '#1c2128' },
    shapes, annotations, dragmode: false,
  };
  const yr = priceRange(closed, f.forming);
  if (yr) { layout.yaxis.range = yr; layout.yaxis.autorange = false; }
  if (hasVol) layout.yaxis2 = { domain: [0, 0.2], gridcolor: '#1c2128' };

  Plotly.react('chart', traces, layout, { displayModeBar: false });
  renderHeader(f.header);
  renderTrade();
  $('h-time').textContent = fmtTime(f.t);
  $('frame-label').textContent = `кадр ${IDX + 1} / ${DOC.frames.length}`;
}

function renderTrade() {
  const el = $('h-trade');
  if (!el) return;
  const tr = tradeAt(IDX);
  if (!tr) {
    el.textContent = '—';
    el.className = '';
    return;
  }
  const k = TRADES.indexOf(tr) + 1;
  const side = tr.side === 'long' ? 'LONG' : 'SHORT';
  el.textContent = `#${k}/${TRADES.length} ${side} `
    + `gross ${tr.gross_pct >= 0 ? '+' : ''}${tr.gross_pct}% / `
    + `net ${tr.net_pct >= 0 ? '+' : ''}${tr.net_pct}%`;
  el.className = tr.net_pct >= 0 ? 'pos' : 'neg';
}

function fmt(v) { return (v === null || v === undefined) ? '—' : v; }

function renderHeader(h) {
  $('h-entry').textContent = fmt(h.entry);
  $('h-pos').textContent = h.position;
  $('h-stop').textContent = fmt(h.stop);
  $('h-target').textContent = fmt(h.target);
  const pnl = $('h-pnl');
  if (h.pnl_pct === null || h.pnl_pct === undefined) {
    pnl.textContent = '—'; pnl.className = '';
  } else {
    pnl.textContent = (h.pnl_pct >= 0 ? '+' : '') + h.pnl_pct.toFixed(2) + '%';
    pnl.className = h.pnl_pct >= 0 ? 'pos' : 'neg';
  }
}

document.addEventListener('keydown', (e) => {
  if (!DOC) return;
  const last = DOC.frames.length - 1;
  if (e.key === 'ArrowRight') IDX = clamp(IDX + 1, 0, last);
  else if (e.key === 'ArrowLeft') IDX = clamp(IDX - 1, 0, last);
  else if (e.key === 'ArrowUp') IDX = jumpToClose(IDX, 10);
  else if (e.key === 'ArrowDown') IDX = jumpToClose(IDX, -10);
  else if (e.key === 'n' || e.key === 'N') IDX = jumpToTrade(IDX, 1);
  else if (e.key === 'p' || e.key === 'P') IDX = jumpToTrade(IDX, -1);
  else if (e.key === 'Home') IDX = 0;
  else if (e.key === 'End') IDX = last;
  else if (e.key === '+' || e.key === '=') YZOOM = clamp(YZOOM * 0.8, 0.05, 20);
  else if (e.key === '-' || e.key === '_') YZOOM = clamp(YZOOM * 1.25, 0.05, 20);
  else if (e.key === '0') YZOOM = 1.0;
  else return;
  e.preventDefault();
  render();
});

$('file').addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => loadDoc(JSON.parse(reader.result));
  reader.readAsText(file);
});

// Optional ?file=path auto-load (works when served over http)
const qp = new URLSearchParams(location.search).get('file');
if (qp) {
  fetch(qp).then(r => r.json()).then(loadDoc).catch(() => {});
}
