// Pictures made from a card: how data flows, what is inside, and the calibration chain.
import {s, h, put, onWidth, textWidth, wrap} from './lib.js';

export const KINDS = [['sense', 'Sees'], ['think', 'Thinks'], ['guard', 'Keeps it safe'], ['act', 'Moves']];

let uid = 0;
function arrowDefs(id, colour = 'var(--ink-2)') {
  return s('defs', {}, s('marker', {id, viewBox: '0 0 10 10', refX: 8.6, refY: 5, markerWidth: 7.5, markerHeight: 7.5, orient: 'auto-start-reverse'},
    s('path', {d: 'M1 1.2 9 5 1 8.8', fill: 'none', stroke: colour, 'stroke-width': 1.9, 'stroke-linecap': 'round', 'stroke-linejoin': 'round'})));
}

// The card lists boxes in reading order; an arrow to an earlier box loops back.
function layers(flow) {
  const at = new Map(flow.nodes.map((n, i) => [n.id, i]));
  const layer = flow.nodes.map(() => 0);
  const fwd = flow.edges.filter(e => at.get(e.from) < at.get(e.to));
  const back = flow.edges.filter(e => at.get(e.from) >= at.get(e.to));
  flow.nodes.forEach((n, i) => {
    for (const e of fwd) if (e.from === n.id) {
      const j = at.get(e.to);
      layer[j] = Math.max(layer[j], layer[i] + 1);
    }
  });
  // A source with nothing before it sits right before what it feeds.
  flow.nodes.forEach((n, i) => {
    if (fwd.some(e => e.to === n.id)) return;
    const next = fwd.filter(e => e.from === n.id).map(e => layer[at.get(e.to)]);
    if (next.length) layer[i] = Math.max(0, Math.min(...next) - 1);
  });
  const cols = [];
  flow.nodes.forEach((n, i) => (cols[layer[i]] ||= []).push(n));
  return {cols: cols.filter(Boolean), fwd, back};
}

function edgeLabel(x, y, text, size, max) {
  const lines = wrap(text, size, max, 500);
  return s('text', {x, y: y - (lines.length - 1) * size * .58, cls: 'edge-label', 'text-anchor': 'middle', 'font-size': size},
    lines.map((t, i) => s('tspan', {x, dy: i ? size * 1.16 : 0}, t)));
}

export function flowDiagram(flow, {mini = false} = {}) {
  const el = h('div', {cls: 'diagram' + (mini ? ' mini' : '')});
  onWidth(el, W => {
    // A mini diagram may shrink a little to stay on one line; a full one re-lays itself instead.
    const flat = mini && drawFlow(flow, W * 1.3, mini);
    put(el, mini && needs(flow) > W && needs(flow) <= W * 1.3 ? fit(flat, W) : drawFlow(flow, W, mini));
  });
  return el;
}

const needs = flow => layers(flow).cols.reduce((sum, c, i) => sum + (i ? 20 : 0) + Math.max(...c.map(n => Math.max(56, textWidth(n.label, 12.5, 600) + 22))), 0);
function fit(svg, W) {
  svg.setAttribute('width', W);
  svg.removeAttribute('height');
  return svg;
}

function drawFlow(flow, W, mini) {
  const {cols, fwd, back} = layers(flow);
  const n = cols.length, id = 'ar' + (++uid);
  const fs = mini ? 12.5 : 17, fsub = 13, fe = 13.5;
  const boxH = mini ? 34 : 78, padX = mini ? 11 : 18;
  const boxW = node => Math.max(mini ? 56 : 118, textWidth(node.label, fs, 600) + 2 * padX,
    mini || !node.sub ? 0 : Math.min(150, textWidth(node.sub, fsub)) + 2 * padX);
  const colW = cols.map(c => Math.max(...c.map(boxW)));
  const minGap = mini ? 20 : 74;
  const need = colW.reduce((a, b) => a + b, 0) + (n - 1) * minGap;
  const rows = Math.max(...cols.map(c => c.length));
  const pos = new Map();
  const out = [arrowDefs(id)];
  const boxes = [], lines = [], labels = [];
  let H;

  if (need <= W) {  // left to right
    const gap = Math.min(mini ? 34 : 150, (W - colW.reduce((a, b) => a + b, 0)) / Math.max(1, n - 1));
    const total = colW.reduce((a, b) => a + b, 0) + gap * (n - 1);
    const vgap = mini ? 12 : 34, loop = back.length && !mini ? 58 : mini ? 0 : 8;
    const inner = rows * boxH + (rows - 1) * vgap;
    H = inner + loop + (mini ? 4 : 14);
    let x = (W - total) / 2;
    cols.forEach((c, i) => {
      const hcol = c.length * boxH + (c.length - 1) * vgap;
      c.forEach((node, k) => pos.set(node.id, {x, y: (mini ? 2 : 7) + (inner - hcol) / 2 + k * (boxH + vgap), w: colW[i], h: boxH}));
      x += colW[i] + gap;
    });
    for (const e of fwd) {
      const a = pos.get(e.from), b = pos.get(e.to);
      const x1 = a.x + a.w, y1 = a.y + a.h / 2, x2 = b.x - 3, y2 = b.y + b.h / 2, m = (x1 + x2) / 2;
      lines.push(s('path', {d: `M${x1} ${y1}C${m} ${y1} ${m} ${y2} ${x2} ${y2}`, cls: 'edge', 'marker-end': `url(#${id})`}));
      if (!mini) labels.push(edgeLabel(m, (y1 + y2) / 2 - (Math.abs(y1 - y2) < 4 ? 10 : -4), e.label, fe, Math.max(60, x2 - x1 - 12)));
    }
    if (!mini) back.forEach((e, i) => {
      const a = pos.get(e.from), b = pos.get(e.to), yb = inner + 36 - i * 4;
      const x1 = a.x + a.w / 2, x2 = b.x + b.w / 2, y1 = a.y + a.h, y2 = b.y + b.h + 3, r = 16, dir = x2 < x1 ? -1 : 1;
      lines.push(s('path', {d: `M${x1} ${y1}V${yb - r}Q${x1} ${yb} ${x1 + dir * r} ${yb}H${x2 - dir * r}Q${x2} ${yb} ${x2} ${yb - r}V${y2}`, cls: 'edge loop', 'marker-end': `url(#${id})`}));
      labels.push(edgeLabel((x1 + x2) / 2, yb + 5, e.label, fe, 300));
    });
  } else {  // top to bottom
    const gap = mini ? 18 : 50, top = 6, side = back.length && !mini ? 92 : 0;
    const inner = W - side;
    cols.forEach((c, i) => {
      const w = Math.min(mini ? 150 : 210, (inner - (c.length - 1) * 14) / c.length);
      const x0 = (inner - c.length * w - (c.length - 1) * 14) / 2;
      c.forEach((node, k) => pos.set(node.id, {x: x0 + k * (w + 14), y: top + i * (boxH + gap), w, h: boxH}));
    });
    H = top + n * boxH + (n - 1) * gap + 8;
    for (const e of fwd) {
      const a = pos.get(e.from), b = pos.get(e.to);
      const x1 = a.x + a.w / 2, y1 = a.y + a.h, x2 = b.x + b.w / 2, y2 = b.y - 3, m = (y1 + y2) / 2;
      lines.push(s('path', {d: `M${x1} ${y1}C${x1} ${m} ${x2} ${m} ${x2} ${y2}`, cls: 'edge', 'marker-end': `url(#${id})`}));
      if (!mini) labels.push(edgeLabel((x1 + x2) / 2 + (Math.abs(x1 - x2) < 4 ? textWidth(e.label, fe) / 2 + 10 : 0), m + 4, e.label, fe, 160));
    }
    if (!mini) back.forEach((e, i) => {
      const a = pos.get(e.from), b = pos.get(e.to), xb = inner + 14 + i * 6, r = 14;
      const x1 = a.x + a.w, y1 = a.y + a.h / 2, x2 = b.x + b.w + 3, y2 = b.y + b.h / 2;
      lines.push(s('path', {d: `M${x1} ${y1}H${xb - r}Q${xb} ${y1} ${xb} ${y1 - r}V${y2 + r}Q${xb} ${y2} ${xb - r} ${y2}H${x2}`, cls: 'edge loop', 'marker-end': `url(#${id})`}));
      labels.push(edgeLabel(xb + textWidth(e.label, fe) / 2 + 8, (y1 + y2) / 2, e.label, fe, 80));
    });
  }
  for (const node of flow.nodes) {
    const p = pos.get(node.id);
    boxes.push(s('g', {cls: 'box box-' + node.kind},
      s('rect', {x: p.x, y: p.y, width: p.w, height: p.h, rx: mini ? 9 : 15}),
      s('text', {x: p.x + p.w / 2, y: p.y + p.h / 2 + (mini || !node.sub ? fs * .34 : -3), 'text-anchor': 'middle', cls: 'box-label', 'font-size': fs}, node.label),
      !mini && node.sub ? s('text', {x: p.x + p.w / 2, y: p.y + p.h / 2 + 19, 'text-anchor': 'middle', cls: 'box-sub', 'font-size': fsub}, node.sub) : null));
  }
  const says = flow.edges.map(e => `${label(flow, e.from)} gives ${e.label} to ${label(flow, e.to)}`).join('. ');
  return s('svg', {viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: 'img', 'aria-label': says}, out, lines, boxes, labels);
}
const label = (flow, id) => (flow.nodes.find(n => n.id === id) || {}).label;

export function kindLegend() {
  return h('div', {cls: 'legend'}, KINDS.map(([k, t]) => h('span', {cls: 'legend-item'}, h('i', {cls: 'dot box-' + k}), t)));
}

// -- inside the network ---------------------------------------------------------

export function networkDiagram(card) {
  const el = h('div', {cls: 'diagram'});
  if (!card.network || !card.network.length) {
    return h('div', {cls: 'scripted'},
      s('svg', {viewBox: '0 0 220 110', width: 220, height: 110, 'aria-hidden': 'true'},
        s('rect', {x: 62, y: 8, width: 96, height: 94, rx: 10, cls: 'paper-sheet'}),
        [30, 46, 62, 78].map((y, i) => s('path', {d: `M78 ${y}H${[138, 128, 142, 112][i]}`, cls: 'paper-line'})),
        s('path', {d: 'M18 55H50M170 55H202', cls: 'edge'}),
        s('path', {d: 'M44 49l7 6-7 6M196 49l7 6-7 6', cls: 'edge'})),
      h('p', {}, h('b', {}, 'No network inside. '), 'A short script written by hand: no training, nothing learned.'));
  }
  onWidth(el, W => put(el, drawNetwork(card, W)));
  return el;
}

function drawNetwork(card, W) {
  const net = card.network, n = net.length;
  const narrow = W < 560, top = 18, H = 330, plot = 232;
  const padL = narrow ? 34 : 60, padR = narrow ? 34 : 60;
  const xs = net.map((_, i) => padL + i * (W - padL - padR) / (n - 1));
  const big = Math.max(...net.map(l => l.size));
  const out = [], cols = net.map(l => {
    const shown = l.size <= 8 ? l.size : Math.round(6 + 4 * Math.sqrt(l.size / big));
    const step = Math.min(27, plot / shown), hgt = (shown - 1) * step;
    const cut = l.size > shown ? Math.floor(shown / 2) : -1;  // where the "and so on" goes
    return Array.from({length: shown}, (_, k) => ({y: top + plot / 2 - hgt / 2 + k * step, skip: k === cut}));
  });
  for (let i = 0; i + 1 < n; i++) {
    for (const a of cols[i]) for (const b of cols[i + 1]) {
      if (a.skip || b.skip) continue;
      out.push(s('path', {d: `M${xs[i]} ${a.y}L${xs[i + 1]} ${b.y}`, cls: 'wire'}));
    }
  }
  net.forEach((l, i) => {
    const kind = i === 0 ? 'sense' : i === n - 1 ? 'act' : 'think';
    for (const c of cols[i]) {
      if (c.skip) out.push([-5, 0, 5].map(d => s('circle', {cx: xs[i], cy: c.y + d, r: 1.7, cls: 'more'})));
      else out.push(s('circle', {cx: xs[i], cy: c.y, r: 8.5, cls: 'neuron box-' + kind}));
    }
    out.push(s('text', {x: xs[i], y: top + plot + 40, 'text-anchor': 'middle', cls: 'net-size'}, l.size));
    out.push(s('text', {x: xs[i], y: top + plot + 62, 'text-anchor': 'middle', cls: 'box-sub', 'font-size': 14}, l.label));
    if (l.act) out.push(s('text', {x: xs[i], y: top + plot + 80, 'text-anchor': 'middle', cls: 'tiny'}, l.act));
  });
  const weights = net.slice(1).reduce((a, l, i) => a + (net[i].size + 1) * l.size, 0);
  return s('svg', {viewBox: `0 0 ${W} ${H + 8}`, width: W, height: H + 8, role: 'img',
    'aria-label': 'Network layers: ' + net.map(l => `${l.label} ${l.size}`).join(', ') + `. ${weights} numbers learned.`}, out);
}
export const netWeights = net => net.slice(1).reduce((a, l, i) => a + (net[i].size + 1) * l.size, 0);

export function portList(card) {
  const col = (title, rows, end, kind) => h('div', {cls: 'ports'}, h('h4', {}, title), rows.map(r => {
    const w = Math.max(7, Math.round(100 * r.size / Math.max(...card.inputs.map(x => x.size), ...card.outputs.map(x => x.size))));
    return h('div', {cls: 'port'}, h('span', {cls: 'port-n'}, r.size), h('span', {cls: 'port-name'}, r.name, h('small', {}, `${r.unit}, ${end === 'from' ? 'from' : 'to'} ${r[end]}`)),
      h('i', {cls: 'port-bar box-' + kind, style: {width: w + 'px'}}));
  }));
  return h('div', {cls: 'port-cols'}, col('What goes in', card.inputs, 'from', 'sense'), col('What comes out', card.outputs, 'to', 'act'));
}

// -- the calibration chain --------------------------------------------------------

export function chainDiagram(state) {  // state: unknown | looking | found | void
  const W = 460, H = 250, id = 'ch' + (++uid);
  const found = state === 'found', q = found ? 'known' : 'unknown';
  const camP = [372, 62], mk = [186, 60], fl = [126, 78], base = [74, 206];
  const look = state === 'looking' ? ' looking' : '';
  return s('svg', {viewBox: `0 0 ${W} ${H}`, cls: 'chain ' + state, role: 'img',
    'aria-label': found ? 'Camera, marker and arm base, every link known' : 'Camera to arm base and marker to flange are not known yet'},
    s('defs', {}, s('marker', {id, viewBox: '0 0 10 10', refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto'}, s('path', {d: 'M1 1.5 8.6 5 1 8.5z', cls: 'chain-head'}))),
    s('path', {d: 'M20 232H440', cls: 'ground'}),
    // what the camera sees
    s('path', {d: `M${camP[0] - 24} ${camP[1] - 4}L${mk[0] + 24} ${mk[1] - 19}M${camP[0] - 24} ${camP[1] + 4}L${mk[0] + 24} ${mk[1] + 19}`, cls: 'sight' + look}),
    s('text', {x: 290, y: 104, cls: 'chain-label', 'text-anchor': 'middle'}, 'sees the marker'),
    // camera to base: what we are after
    s('path', {d: `M${camP[0] + 2} ${camP[1] + 26}C${camP[0]} 190 250 218 ${base[0] + 40} 214`, cls: 'link ' + q}),
    s('text', {x: 208, y: 180, cls: 'chain-label', 'text-anchor': 'middle'}, s('tspan', {cls: 'q'}, found ? '✓ ' : '? '), 'where the camera is'),
    // the arm
    s('path', {d: `M${base[0]} ${base[1]}L52 130 98 70 ${fl[0]} ${fl[1]}`, cls: 'arm'}),
    s('path', {d: `M52 130h.1M98 70h.1`, cls: 'joint'}),
    s('path', {d: `M${base[0] - 26} 231v-18q0-8 8-8h36q8 0 8 8v18z`, cls: 'base'}),
    s('text', {x: 100, y: 142, cls: 'chain-label'}, 'joint angles: known'),
    // marker on flange
    s('path', {d: `M${fl[0]} ${fl[1]}L${mk[0] - 22} ${mk[1] + 4}`, cls: 'link ' + q}),
    s('text', {x: 150, y: 22, cls: 'chain-label', 'text-anchor': 'middle'}, s('tspan', {cls: 'q'}, found ? '✓ ' : '? '), 'where the marker sits'),
    s('g', {transform: `translate(${mk[0]} ${mk[1]})`}, s('rect', {x: -22, y: -22, width: 44, height: 44, rx: 4, cls: 'card-white'}),
      s('rect', {x: -16, y: -16, width: 32, height: 32, rx: 2, cls: 'ink-fill'}), s('rect', {x: -9, y: -9, width: 18, height: 18, cls: 'card-white flat'}), s('rect', {x: -4, y: -4, width: 8, height: 8, cls: 'ink-fill'})),
    s('g', {transform: `translate(${camP[0]} ${camP[1]})`}, s('rect', {x: -18, y: -18, width: 44, height: 36, rx: 9, cls: 'ink-fill'}), s('path', {d: 'M-18 -8L-30 -14V14L-18 8z', cls: 'ink-fill'}), s('circle', {cx: 6, cy: 0, r: 8, cls: 'lens'})));
}
