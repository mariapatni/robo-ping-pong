// The loss chart: overlaid on Policies, alone (parent ghosted) on a policy's page.
import {s, h, put, add, onWidth, showTip, hideTip, colour, fmt, millions, textWidth} from './lib.js';

const SPAN = 0.06;   // smooth over 6% of a run
// Square root, either side of zero: small losses get room, and a loss may dip below zero.
const root = v => Math.sign(v) * Math.sqrt(Math.abs(v));

export function smooth(v) {
  const w = Math.max(1, Math.round(v.length * SPAN / 2));
  return v.map((_, i) => {  // nearer points count more
    let sum = 0, k = 0;
    for (let j = Math.max(0, i - w); j <= Math.min(v.length - 1, i + w); j++) {
      const c = 1 - Math.abs(i - j) / (w + 1);
      sum += c * v[j]; k += c;
    }
    return sum / k;
  });
}

function seriesOf(p, metric) {
  if (metric === 'score') {
    const pts = p.curves.step.map((x, i) => [x, p.curves.score[i]]).filter(d => d[1] !== null);
    return {p, pts, raw: null};
  }
  const sm = smooth(p.curves.loss);
  return {p, pts: p.curves.step.map((x, i) => [x, sm[i]]), raw: p.curves.step.map((x, i) => [x, p.curves.loss[i]])};
}

function niceTicks(lo, hi, n) {
  const span = hi - lo || 1, raw = span / n, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map(k => k * mag).find(k => k >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(+v.toPrecision(10));
  return out;
}

// opts: {series: [policies], ghost: policy|null, metric, only: id|null, onPick(id), height, label}
export function lossChart(opts) {
  const el = h('div', {cls: 'chart'});
  const st = {...opts};
  const redraw = onWidth(el, W => { hideTip(); put(el, draw(W, st)); });
  return {el, set(next) { Object.assign(st, next); redraw(); }};
}

function draw(W, o) {
  const H = o.height || 420, m = {l: 56, r: 18, t: 14, b: 48};
  const all = o.series.filter(p => p.curves && p.curves.step.length).map(p => seriesOf(p, o.metric)).filter(x => x.pts.length);
  const ghost = o.ghost && o.ghost.curves ? seriesOf(o.ghost, o.metric) : null;
  if (!all.length) return h('p', {cls: 'quiet'}, 'No points yet.');
  const isLoss = o.metric !== 'score';
  const only = o.only ? all.filter(x => x.p.id === o.only) : all;
  const shown = only.length ? only : all;
  const scope = [...shown, ...(ghost ? [ghost] : [])];
  const xs = scope.flatMap(d => d.pts.map(p => p[0]));
  let x0 = Math.min(...xs), x1 = Math.max(...xs);
  if (x0 < (x1 - x0) * .6) x0 = 0;
  const pad = (x1 - x0) * .02; x1 += pad; if (x0 > 0) x0 -= pad;
  const ys = scope.flatMap(d => d.pts.map(p => p[1]));
  const y0 = Math.min(0, Math.min(...ys) * 1.2), y1 = Math.max(...ys) * 1.2 || 1;
  const X = v => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r);
  const Y = v => {
    const k = isLoss ? (root(v) - root(y0)) / (root(y1) - root(y0)) : (v - y0) / (y1 - y0);
    return H - m.b - Math.max(-.02, Math.min(1.02, k)) * (H - m.t - m.b);
  };
  const path = pts => 'M' + pts.map(p => `${X(p[0]).toFixed(1)} ${Y(p[1]).toFixed(1)}`).join('L');
  const g = [];
  const yt = isLoss ? [0, .01, .05, .1, .2, .3, .5, 1, 2, 5, 10, 20, 50, 100].filter(v => v >= y0 && v <= y1) : niceTicks(y0, y1, 5);
  for (const t of yt) {
    g.push(s('path', {d: `M${m.l} ${Y(t)}H${W - m.r}`, cls: 'grid'}));
    g.push(s('text', {x: m.l - 10, y: Y(t) + 4.5, 'text-anchor': 'end', cls: 'tick'}, String(t)));
  }
  for (const t of niceTicks(x0, x1, W < 560 ? 4 : 7)) {
    g.push(s('text', {x: X(t), y: H - m.b + 22, 'text-anchor': 'middle', cls: 'tick'}, String(+(t / 1e6).toFixed(2))));
  }
  g.push(s('path', {d: `M${m.l} ${H - m.b}H${W - m.r}`, cls: 'axis'}));
  g.push(s('text', {x: W - m.r, y: H - 6, 'text-anchor': 'end', cls: 'axis-name'}, 'training steps, millions'));

  const lines = [];
  if (ghost) lines.push(s('path', {d: path(ghost.pts), cls: 'line ghost', stroke: colour(ghost.p)}));
  if (o.only) for (const d of all) if (d.p.id !== o.only && o.ghostOthers) lines.push(s('path', {d: path(d.pts), cls: 'line ghost', stroke: colour(d.p)}));
  for (const d of shown) {
    if (shown.length === 1 && d.raw) lines.push(s('path', {d: path(d.raw), cls: 'line raw', stroke: colour(d.p)}));
  }
  for (const d of shown) {
    lines.push(s('path', {d: path(d.pts), cls: 'line', stroke: colour(d.p), 'stroke-dasharray': d.p.dashed ? '7 5' : null}));
    if (!isLoss) for (const p of d.pts) lines.push(s('circle', {cx: X(p[0]), cy: Y(p[1]), r: 4.5, cls: 'mk', fill: colour(d.p)}));
    const e = d.pts[d.pts.length - 1];
    lines.push(s('circle', {cx: X(e[0]), cy: Y(e[1]), r: 5, cls: 'mk', fill: colour(d.p)}));
  }
  if (o.onPick) for (const d of shown) {
    lines.push(s('path', {d: path(d.pts), cls: 'hit', onclick: ev => { ev.stopPropagation(); o.onPick(d.p.id); }}));
  }
  const labels = placeLabels(scope, X, Y, {W, H, m}, shown);

  const cross = s('g', {cls: 'cross', visibility: 'hidden'});
  const svg = s('svg', {viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: 'img', tabindex: 0,
    'aria-label': (o.label || 'Training loss') + ': ' + shown.map(d => d.p.name).join(', ')}, g, lines, labels, cross);
  const at = (px, cx, cy) => {
    const v = x0 + (px - m.l) / (W - m.l - m.r) * (x1 - x0);
    const near = scope.map(d => {
      let best = d.pts[0];
      for (const p of d.pts) if (Math.abs(p[0] - v) < Math.abs(best[0] - v)) best = p;
      return {d, p: best};
    }).filter(q => Math.abs(q.p[0] - v) < (x1 - x0) * (isLoss ? .02 : .06));
    if (!near.length) { cross.setAttribute('visibility', 'hidden'); return hideTip(); }
    const snap = near.reduce((a, b) => Math.abs(a.p[0] - v) < Math.abs(b.p[0] - v) ? a : b).p[0];
    put(cross, s('path', {d: `M${X(snap)} ${m.t}V${H - m.b}`, cls: 'cross-line'}),
      near.map(q => s('circle', {cx: X(q.p[0]), cy: Y(q.p[1]), r: 5, cls: 'mk', fill: colour(q.d.p)})));
    cross.setAttribute('visibility', 'visible');
    showTip(cx, cy, h('div', {cls: 'tip-head'}, millions(snap) + ' steps'),
      near.sort((a, b) => b.p[1] - a.p[1]).map(q => h('div', {cls: 'tip-row'}, h('i', {cls: 'key', style: {background: colour(q.d.p)}}),
        h('b', {}, isLoss ? fmt(q.p[1]) : Math.round(q.p[1]) + ' s'), h('span', {}, q.d.p.name))));
  };
  svg.addEventListener('pointermove', ev => {
    const r = svg.getBoundingClientRect();
    const px = (ev.clientX - r.left) * W / r.width;
    if (px < m.l || px > W - m.r) { cross.setAttribute('visibility', 'hidden'); return hideTip(); }
    at(px, ev.clientX, ev.clientY);
  });
  svg.addEventListener('pointerleave', () => { cross.setAttribute('visibility', 'hidden'); hideTip(); });
  let kx = (m.l + W - m.r) / 2;
  svg.addEventListener('keydown', ev => {
    if (ev.key !== 'ArrowLeft' && ev.key !== 'ArrowRight') return;
    ev.preventDefault();
    kx = Math.max(m.l, Math.min(W - m.r, kx + (ev.key === 'ArrowLeft' ? -14 : 14)));
    const r = svg.getBoundingClientRect();
    at(kx, r.left + kx * r.width / W, r.top + r.height / 2);
  });
  svg.addEventListener('blur', () => { cross.setAttribute('visibility', 'hidden'); hideTip(); });
  return svg;
}

// Put each name beside its own line, where it covers least.
function placeLabels(scope, X, Y, {W, H, m}, shown) {
  if (scope.length < 2) return [];
  const fs = 14, taken = [], pts = [];
  for (const d of scope) for (let i = 0; i + 1 < d.pts.length; i++) {
    const [ax, ay, bx, by] = [X(d.pts[i][0]), Y(d.pts[i][1]), X(d.pts[i + 1][0]), Y(d.pts[i + 1][1])];
    const k = Math.max(1, Math.ceil(Math.hypot(bx - ax, by - ay) / 7));
    for (let j = 0; j < k; j++) pts.push([ax + (bx - ax) * j / k, ay + (by - ay) * j / k]);
  }
  const out = [];
  for (const d of scope) {
    const w = textWidth(d.p.name, fs, 600) + 18, n = d.pts.length;
    let best = null;
    const tryAt = (x, y, cost, ax, ay) => {
      const b = {x0: x - 3, x1: x + w + 3, y0: y - 11, y1: y + 8};
      if (b.x0 < m.l + 2 || b.x1 > W - 4 || b.y0 < 2 || b.y1 > H - m.b - 2) return;
      for (const t of taken) if (b.x0 < t.x1 && b.x1 > t.x0 && b.y0 < t.y1 && b.y1 > t.y0) return;
      for (const [px, py] of pts) if (px > b.x0 && px < b.x1 && py > b.y0 - 3 && py < b.y1 + 3) cost += 6;
      if (!best || cost < best.cost) best = {x, y, cost, b, ax, ay};
    };
    const e = d.pts[n - 1];
    tryAt(X(e[0]) + 11, Y(e[1]) + 2, 0);
    for (let k = 0; k <= 10; k++) {
      const p = d.pts[Math.min(n - 1, Math.round(k * (n - 1) / 10))];
      for (const dy of [-20, 24, -38, 42, -58, 62, 84, -80]) tryAt(X(p[0]) - w / 2, Y(p[1]) + dy, 2 + Math.abs(dy) / 10 + (k === 0 ? 1 : 0), X(p[0]), Y(p[1]));
    }
    if (!best) continue;
    taken.push(best.b);
    if (best.ax !== undefined && Math.abs(best.y - best.ay) > 30) {
      out.push(s('path', {d: `M${best.x + w / 2} ${best.y + (best.ay > best.y ? 8 : -12)}L${best.ax} ${best.ay}`, cls: 'leader'}));
    }
    out.push(s('circle', {cx: best.x + 5, cy: best.y - 1, r: 5, fill: colour(d.p), cls: 'mk', opacity: shown.includes(d) ? 1 : .5}),
      s('text', {x: best.x + 15, y: best.y + 4, cls: 'line-label', 'font-size': fs}, d.p.name));
  }
  return out;
}

export function spark(p, W = 132, H = 40) {
  if (!p.curves || p.curves.step.length < 2) return null;
  const v = smooth(p.curves.loss).map(root);
  const lo = Math.min(...v), hi = Math.max(...v), n = v.length;
  const d = 'M' + v.map((y, i) => `${(3 + i / (n - 1) * (W - 6)).toFixed(1)} ${(H - 4 - (y - lo) / (hi - lo || 1) * (H - 8)).toFixed(1)}`).join('L');
  return s('svg', {viewBox: `0 0 ${W} ${H}`, width: W, height: H, 'aria-hidden': 'true', cls: 'spark'}, s('path', {d, cls: 'line', stroke: p.ink ? 'var(--accent)' : colour(p)}));
}

export function numbersTable(ps) {
  const rows = ps.filter(p => p.curves && p.curves.step.length).map(p => {
    const v = smooth(p.curves.loss), sc = p.curves.score.filter(x => x !== null);
    return h('tr', {}, h('td', {}, h('i', {cls: 'key', style: {background: colour(p)}}), p.name), h('td', {}, millions(p.curves.step[0])), h('td', {}, millions(p.curves.step.at(-1))),
      h('td', {}, fmt(v[0])), h('td', {}, fmt(v.at(-1))), h('td', {}, sc.length ? Math.round(Math.max(...sc)) + ' s' : '–'));
  });
  return h('details', {cls: 'fold'}, h('summary', {}, 'Show the numbers'),
    h('div', {cls: 'scroll-x'}, h('table', {}, h('thead', {}, h('tr', {}, ['Policy', 'First step', 'Last step', 'First loss', 'Last loss', 'Best test'].map(t => h('th', {}, t)))), h('tbody', {}, rows))));
}
