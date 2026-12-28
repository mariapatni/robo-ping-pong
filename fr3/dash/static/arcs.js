// The end of a run, drawn: where the policy expected the ball to go after each hit (dashed) and where it went (solid).
import {h, put, get, onWidth} from './lib.js';

const VIEWS = [['Side to side', 2], ['Toward and away from the robot', 1]];  // column of [t, x, y, z]
const TOP = 240, LOW = -110, WIDE = 190;  // mm shown

export async function arcsView(root, run, play) {
  const d = await get('/api/longest/arcs?run=' + run), H = d.hits;
  if (!H.length) return put(root, h('p', {cls: 'quiet'}, 'This run logged no flights to draw.'));
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const C = {seen: css('--s1'), said: css('--s5'), ink: css('--ink'), soft: css('--ink-3'), rule: css('--rule-2')};
  const t0 = H[0].t, last = H[H.length - 1], t1 = (last.seen.length ? last.seen[last.seen.length - 1][0] : last.t) + .3;
  let now = Math.max(t0, t1 - (play ? 20 : 4)), going = play, rate = 1, prev = null, W = 0, live = true;
  const cv = h('canvas', {cls: 'arcs', role: 'img', 'aria-label': 'Expected and real ball paths after each hit'}), say = h('p', {cls: 'arcs-say'});
  const slide = h('input', {type: 'range', min: t0, max: t1, step: .01, 'aria-label': 'Time', oninput: ev => { now = +ev.target.value; going = false; btn.textContent = 'Play'; draw(); }});
  const btn = h('button', {cls: 'btn slim', onclick: () => { going = !going; if (going && now >= t1 - .05) now = Math.max(t0, t1 - 20); btn.textContent = going ? 'Pause' : 'Play'; prev = null; if (going) requestAnimationFrame(step); }}, going ? 'Pause' : 'Play');
  const slow = h('button', {cls: 'btn slim', onclick: () => { rate = rate === 1 ? .25 : 1; slow.textContent = rate === 1 ? 'Slow motion' : 'Full speed'; }}, 'Slow motion');
  const hop = n => () => { let i = index() + n; i = Math.max(0, Math.min(H.length - 1, i)); const e = H[i + 1] ? H[i + 1].t - .01 : t1; now = e; going = false; btn.textContent = 'Play'; draw(); };
  const worst = [...H.keys()].filter(i => H[i].miss != null).sort((a, b) => H[b].miss - H[a].miss).slice(0, 5);
  put(root, h('div', {cls: 'arcs-key'}, h('span', {}, h('i', {cls: 'k-said'}), 'where it should have gone'), h('span', {}, h('i', {cls: 'k-seen'}), 'where it went')), cv, say, slide,
    h('div', {cls: 'lb-picks'}, btn, slow, h('button', {cls: 'btn slim', onclick: hop(-1)}, 'Hit before'), h('button', {cls: 'btn slim', onclick: hop(1)}, 'Hit after')),
    h('p', {cls: 'quiet'}, 'Biggest surprises: ', worst.map(i => [h('button', {cls: 'link', onclick: () => { now = (H[i + 1] || last).t - .01; going = false; btn.textContent = 'Play'; draw(); }}, `${H[i].miss.toFixed(0)} mm, ${(last.t - H[i].t).toFixed(1)} s before the last hit`), ' · '])),
    d.rebuilt ? h('p', {cls: 'quiet'}, 'This run did not log what the policy expected, so the dashed line is a plain bounce worked out from the paddle.') : null);
  const index = () => { let a = 0, b = H.length - 1; while (a < b) { const m = (a + b + 1) >> 1; if (H[m].t <= now) a = m; else b = m - 1; } return a; };

  function draw() {
    if (!W) return;
    const two = W > 560, pw = two ? (W - 24) / 2 : W, ph = pw * (TOP - LOW) / (2 * WIDE), dpr = devicePixelRatio || 1, tall = two ? ph : ph * 2 + 24;
    cv.width = W * dpr; cv.height = tall * dpr; cv.style.height = tall + 'px';
    const g = cv.getContext('2d'), i = index(), k = pw / (2 * WIDE);
    g.scale(dpr, dpr);
    VIEWS.forEach(([name, col], v) => {
      g.save();
      g.translate(two ? v * (pw + 24) : 0, two ? 0 : v * (ph + 24));
      g.beginPath(); g.rect(0, 0, pw, ph); g.clip();
      const X = x => pw / 2 + x * k, Y = z => (TOP - z) * k;
      const path = (P, upto) => { g.beginPath(); P.filter(p => p[0] <= upto).forEach((p, n) => n ? g.lineTo(X(p[col]), Y(p[3])) : g.moveTo(X(p[col]), Y(p[3]))); g.stroke(); };
      g.font = `600 14px ${css('--sans')}`; g.fillStyle = C.ink; g.fillText(name, 10, 20);
      g.lineWidth = 2; g.lineCap = 'round';
      for (let j = Math.max(0, i - 2); j < i; j++) { g.globalAlpha = .13 * (j - i + 4); g.strokeStyle = C.seen; path(H[j].seen, 1e9); }
      g.globalAlpha = 1;
      const c = H[i], lean = c.lean[col - 1], px = c.seen[0][col] - (col === 1 ? c.x : c.y), z = c.seen[0][3] - 20;
      g.strokeStyle = C.ink; g.lineWidth = 5; g.beginPath(); g.moveTo(X(px - d.blade_mm), Y(z + lean * d.blade_mm)); g.lineTo(X(px + d.blade_mm), Y(z - lean * d.blade_mm)); g.stroke();
      g.lineWidth = 2; g.strokeStyle = C.said; g.setLineDash([7, 6]); path(c.said, 1e9); g.setLineDash([]);
      g.strokeStyle = C.seen; path(c.seen, now);
      const at = c.seen.filter(p => p[0] <= now).pop() || c.seen[0];
      g.fillStyle = C.seen; g.beginPath(); g.arc(X(at[col]), Y(at[3]), Math.max(5, 20 * k), 0, 7); g.fill();
      g.restore();
      g.strokeStyle = C.rule; g.lineWidth = 1; g.strokeRect(two ? v * (pw + 24) + .5 : .5, two ? .5 : v * (ph + 24) + .5, pw - 1, ph - 1);
    });
    const c = H[i], off = Math.hypot(c.x, c.y);
    say.textContent = `${i === H.length - 1 ? 'Last hit' : `${H.length - 1 - i} before the last`}: ${off.toFixed(0)} mm from the middle of the paddle (edge at ${d.blade_mm.toFixed(0)}). ` + (c.miss == null ? 'After it the ball was lost.' : `It came down ${c.miss.toFixed(0)} mm from where it should have.`);
    slide.value = now;
  }
  function step(ms) {
    if (!live || !going || !cv.isConnected) return;
    if (prev !== null) now += rate * Math.min(.1, (ms - prev) / 1000);
    prev = ms;
    if (now >= t1) { now = t1; going = false; btn.textContent = 'Play'; }
    draw();
    if (going) requestAnimationFrame(step);
  }
  onWidth(cv.parentElement, w => { W = w; draw(); });
  if (going) requestAnimationFrame(step);
  return () => { live = false; };
}
