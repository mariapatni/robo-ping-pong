// Small helpers. Text always goes in as text, never as HTML.
const NS = 'http://www.w3.org/2000/svg';

function fill(el, attrs, kids) {
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'style') for (const [p, x] of Object.entries(v)) el.style.setProperty(p, x);
    else if (k === 'value') el.value = v;
    else el.setAttribute(k === 'cls' ? 'class' : k, v === true ? '' : v);
  }
  add(el, kids);
  return el;
}
export function add(el, ...kids) {
  for (const k of kids.flat(9)) {
    if (k === null || k === undefined || k === false) continue;
    el.append(k instanceof Node ? k : document.createTextNode(String(k)));
  }
  return el;
}
export const h = (tag, attrs, ...kids) => fill(document.createElement(tag), attrs, kids);
export const s = (tag, attrs, ...kids) => fill(document.createElementNS(NS, tag), attrs, kids);
export const put = (el, ...kids) => { el.replaceChildren(); return add(el, kids); };

export async function get(url) {
  const r = await fetch(url, {cache: 'no-store'});
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
export async function post(url, body = {}) {
  const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

let toastTimer;
export function toast(text) {
  const t = document.getElementById('toast');
  t.textContent = text;
  t.classList.add('on');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove('on'), 5200);
}

const tip = () => document.getElementById('tip');
export function showTip(x, y, ...kids) {
  const t = tip();
  put(t, ...kids);
  t.hidden = false;
  const r = t.getBoundingClientRect();
  const left = x + 18 + r.width > innerWidth ? x - r.width - 18 : x + 18;
  t.style.left = Math.max(8, left) + 'px';
  t.style.top = Math.max(8, Math.min(y - r.height / 2, innerHeight - r.height - 8)) + 'px';
}
export const hideTip = () => { tip().hidden = true; };

export const STATUS = {training: 'Training', trained: 'Trained', deployable: 'Ready to run', retired: 'Retired'};
export const KIND = {real: 'real', sim: 'sim', spec: 'spec', guess: 'guess'};
export const colour = p => p.colour ? `var(--s${p.colour})` : 'var(--ink-3)';
export const tag = kind => h('span', {cls: 'tag tag-' + kind}, KIND[kind] || kind);
export const status = st => h('span', {cls: 'status status-' + st}, STATUS[st] || st);
export const millions = v => {
  const m = v / 1e6;
  return (m >= 10 ? m.toFixed(0) : m.toFixed(1).replace(/\.0$/, '')) + ' M';
};
export const fmt = v => {
  const a = Math.abs(v);
  if (a === 0) return '0';
  return a >= 100 ? v.toFixed(0) : a >= 10 ? v.toFixed(1) : a >= 1 ? v.toFixed(1) : v.toFixed(a >= .1 ? 2 : 3);
};
export const num = v => Number.isInteger(v) ? v.toLocaleString('en-US') : String(+v.toFixed(2));
// Draw again when the width changes: diagrams are laid out, not stretched.
export function onWidth(el, draw) {
  let last = 0;
  const ro = new ResizeObserver(() => {
    if (!el.isConnected) return;
    const w = Math.round(el.clientWidth);
    if (w && w !== last) { last = w; draw(w); }
  });
  ro.observe(el);
  return () => { last = 0; const w = el.clientWidth; if (w) { last = w; draw(w); } };
}

const meter = document.createElement('canvas').getContext('2d');
export function textWidth(t, px, weight = 500) {
  meter.font = `${weight} ${px}px ${getComputedStyle(document.body).fontFamily}`;
  return meter.measureText(t).width;
}
export function wrap(t, px, max, weight) {
  const lines = [];
  for (const w of String(t).split(/\s+/)) {
    const last = lines[lines.length - 1];
    if (last && textWidth(last + ' ' + w, px, weight) <= max) lines[lines.length - 1] = last + ' ' + w;
    else lines.push(w);
  }
  return lines;
}
