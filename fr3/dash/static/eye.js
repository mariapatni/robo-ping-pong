// Ball eye: how the cameras find the ball, resting and in the air. Picture first; numbers tagged real / sim.
import {h, s, add, put, get} from './lib.js';

const tag = k => h('span', {cls: 'tag tag-' + (k === 'real' ? 'real' : 'sim')}, k);

// The room's colours on Lab's b axis (blue to yellow), hand-picked from one frame of Camera A, lights on (real).
// From out/fr3/cams/ball_colour.json, 2026-12-06. The finder keeps pixels with b above the threshold AND a in range.
const COLOURS = {
  threshold: 158, window: [156, 162], aRange: [108, 165],
  rows: [
    {name: 'Orange ball', b: [162, 172], a: [119, 149], keep: true},
    {name: 'Table top', b: [141, 154], a: null, keep: false},
    {name: 'Red paddle rubber', b: [143, 148], a: [181, 182], keep: false},
    {name: 'Arm’s orange ring', b: [130, 136], a: null, keep: false},
  ],
};

const STEPS = [
  {id: 'pic', label: 'Picture', sub: '1280 x 720, 85 fps', kind: 'sense'},
  {id: 'col', label: 'Colour test', sub: 'Lab: orange is high b', kind: 'think'},
  {id: 'blob', label: 'Round blob', sub: 'centre + size in px', kind: 'think'},
  {id: 'rest', label: 'Resting', sub: 'sight line meets paddle', kind: 'think'},
  {id: 'fly', label: 'Flying', sub: 'Kalman filter', kind: 'think'},
  {id: 'out', label: 'Ball in 3D', sub: '+ where it will land', kind: 'act'},
];

function pipeline() {
  const W = 1000, H = 250, bw = 136, bh = 62;
  const pos = {pic: [6, 94], col: [206, 94], blob: [406, 94], rest: [620, 30], fly: [620, 158], out: [858, 94]};
  const svg = s('svg', {viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Picture, colour test, round blob; then the paddle plane if resting or the Kalman filter if flying; then the ball in 3D and its landing.', cls: 'eye-flow'});
  add(svg, s('defs', {}, s('marker', {id: 'eye-ar', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto'}, s('path', {d: 'M0,0L10,5L0,10z', fill: 'var(--ink-2)'}))));
  const mid = id => [pos[id][0] + bw / 2, pos[id][1] + bh / 2];
  const arrow = (a, b, label, dy = -8) => {
    const [x1, y1] = [pos[a][0] + bw, mid(a)[1]], [x2, y2] = [pos[b][0], mid(b)[1]];
    add(svg, s('path', {d: `M${x1} ${y1} C${x1 + 30} ${y1} ${x2 - 30} ${y2} ${x2 - 2} ${y2}`, fill: 'none', stroke: 'var(--ink-2)', 'stroke-width': 1.6, 'marker-end': 'url(#eye-ar)'}));
    if (label) add(svg, s('text', {x: (x1 + x2) / 2, y: (y1 + y2) / 2 + dy, 'text-anchor': 'middle', cls: 'line-label', 'font-size': 13}, label));
  };
  arrow('pic', 'col', 'pixels', -14); arrow('col', 'blob', 'mask', -14); arrow('blob', 'rest'); arrow('blob', 'fly');
  arrow('rest', 'out', 'exact depth', -14); arrow('fly', 'out', 'estimated', 26);
  for (const st of STEPS) {
    const [x, y] = pos[st.id];
    add(svg, s('g', {cls: 'box box-' + st.kind}, s('rect', {x, y, width: bw, height: bh, rx: 12}),
      s('text', {x: x + bw / 2, y: y + 26, 'text-anchor': 'middle', 'font-weight': 700, 'font-size': 15}, st.label),
      s('text', {x: x + bw / 2, y: y + 46, 'text-anchor': 'middle', 'font-size': 12, fill: 'var(--ink-2)'}, st.sub)));
  }
  return svg;
}

function colourChart() {
  const W = 760, rowH = 40, top = 34, left = 190, lo = 125, hi = 180, H = top + COLOURS.rows.length * rowH + 30;
  const X = b => left + (W - left - 20) * (b - lo) / (hi - lo);
  const svg = s('svg', {viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Only the ball is yellow enough on the b axis to pass the threshold at 158; the red rubber also fails the a test.', cls: 'eye-colour'});
  add(svg, s('rect', {x: X(COLOURS.window[0]), y: top - 10, width: X(COLOURS.window[1]) - X(COLOURS.window[0]), height: COLOURS.rows.length * rowH + 6, fill: 'var(--chip)'}));
  add(svg, s('line', {x1: X(COLOURS.threshold), x2: X(COLOURS.threshold), y1: top - 16, y2: top + COLOURS.rows.length * rowH, stroke: 'var(--ink)', 'stroke-width': 2, 'stroke-dasharray': '5 4'}));
  add(svg, s('text', {x: X(COLOURS.threshold) + 6, y: top - 18, 'font-size': 12, fill: 'var(--ink-2)'}, 'threshold 158'));
  COLOURS.rows.forEach((r, i) => {
    const y = top + i * rowH;
    add(svg, s('text', {x: left - 12, y: y + 18, 'text-anchor': 'end', 'font-size': 14, 'font-weight': r.keep ? 700 : 400}, r.name));
    add(svg, s('rect', {x: X(r.b[0]), y: y + 6, width: Math.max(4, X(r.b[1]) - X(r.b[0])), height: 18, rx: 6, fill: r.keep ? 'var(--s5)' : 'var(--rule-2)'}));
    const note = r.keep ? 'kept' : r.a && r.a[0] > COLOURS.aRange[1] ? 'too red (a 181) and too blue' : 'too blue';
    add(svg, s('text', {x: X(r.b[1]) + 8, y: y + 20, 'font-size': 12, fill: 'var(--ink-2)'}, note));
  });
  for (let b = 130; b <= 180; b += 10) add(svg, s('text', {x: X(b), y: H - 6, 'text-anchor': 'middle', 'font-size': 12, fill: 'var(--ink-3)'}, b));
  add(svg, s('text', {x: left - 12, y: H - 6, 'text-anchor': 'end', 'font-size': 12, fill: 'var(--ink-3)'}, 'b: bluer ← → yellower'));
  return svg;
}

const NUMBERS = [
  {label: 'Ball found, resting on the real paddle', value: '99%', kind: 'real', note: 'Camera A at balance home, room lights on'},
  {label: 'Finder time per picture', value: '1.4 ms', kind: 'real', note: 'budget at 85 fps: 11.8 ms'},
  {label: 'Resting ball, drawn pictures', value: '1.4 mm', kind: 'sim', note: 'the paddle plane gives depth'},
  {label: 'Flying, one camera, drawn pictures', value: '8-14 mm', kind: 'sim', note: 'depth from size and fall'},
  {label: 'Flying, two cameras, drawn pictures', value: '0.3 mm', kind: 'sim', note: 'lines of sight cross; real calibration adds a few mm'},
  {label: 'Landing guess miss, full sim, two cameras', value: '9 mm', kind: 'sim', note: 'one camera: 14-23 mm'},
];

export async function eyePage(root, alive) {
  add(root, h('div', {cls: 'page-head'}, h('h1', {}, 'Ball eye'),
    h('p', {cls: 'lead'}, 'How the cameras find the orange ball: no neural network, just colour, shape and geometry.')));
  add(root, h('section', {cls: 'panel'}, h('h2', {}, 'From picture to ball'), pipeline(),
    h('p', {cls: 'eli5-text'}, 'Like spotting an orange in a basket: look for the right colour, check it is round, and note where it is and how big it looks. ' +
      'On the paddle, where it sits tells you how far away it is. In the air, one camera has to guess the distance from how big the ball looks; two cameras just see where their sight lines cross.')));

  const views = h('div', {cls: 'eye-views'});
  add(root, h('section', {cls: 'panel'}, h('div', {cls: 'panel-head'}, h('h2', {}, 'Live, with what the tracker sees'), h('span', {cls: 'quiet'}, 'yellow ring: the blob it found · green outline: where it looks · white dot and cross: the filter’s ball and its landing')),
    views, h('p', {cls: 'quiet'}, 'Start it from tmux (it only reads the arm, never moves it): ', h('code', {}, '.venv/bin/python -m fr3.cams.flight --watch --cams a b'))));

  add(root, h('section', {cls: 'panel'}, h('h2', {}, 'Why orange, and why Lab colour, not HSV'), colourChart(),
    h('p', {}, 'Lab splits a colour into lightness (L) and two colour axes: a (green to red) and b (blue to yellow). Orange is far up b; the red rubber is far up a; the table and the arm’s rings are lower on b. ' +
      'HSV would work too, but its hue wraps round at red, right where the rubber and the ball sit, and it mixes brightness into the colour. Inside a small window the threshold is picked for that window (Otsu), within the range measured in this room.'),
    h('p', {cls: 'quiet'}, 'Measured by hand from one frame, ball on the table (real). Redo with ', h('code', {}, 'fr3.cams.ball --measure'), ' once the ball sits on the paddle.')));

  add(root, h('section', {cls: 'panel'}, h('h2', {}, 'Then: round, and where'), h('ol', {cls: 'eye-steps'},
    h('li', {}, h('b', {}, 'Look where it should be. '), 'A small window around where the filter expects the ball in this picture; if lost, a column above the paddle (the blade’s outline projected up to 70 cm). The arm and the room stay out.'),
    h('li', {}, h('b', {}, 'Keep round blobs. '), '3 to 25 px in radius, round enough, filled enough. Its centre is the middle of the mask, its size half its width.'),
    h('li', {}, h('b', {}, 'Resting or flying? '), 'Found outside the blade, or jumping between pictures, or two cameras say it is 3 cm up: flying. Flying but still on the paddle plane for five pictures: resting again.'),
    h('li', {}, h('b', {}, 'Depth. '), 'Resting: the line of sight meets the plane one ball radius above the face. Flying: the Kalman filter (the bounce policy’s own) blends each picture with where the ball should be by now, given gravity and air, and predicts where it comes down.'))));

  add(root, h('section', {cls: 'panel'}, h('h2', {}, 'How well it does'), h('div', {cls: 'eye-nums'},
    NUMBERS.map(n => h('div', {cls: 'eye-num'}, h('b', {}, n.value), h('span', {}, n.label, ' ', tag(n.kind)), h('small', {cls: 'quiet'}, n.note))))));

  add(root, h('details', {cls: 'fold panel'}, h('summary', {}, 'Is there a neural network anywhere?'),
    h('p', {}, 'Not in use. A small network that finds the ball in any light (fr3/eye) was timed at 0.06 ms near the last ball, and its training pictures were labelled and reviewed, but it has not been trained. ' +
      'The colour finder works under the room lights; the network is the plan for daylight and glare from the bay window.')));

  let key = '', imgs = {};
  const draw = async () => {
    if (!alive()) return;
    try {
      const cams = (await get('/api/cameras')).filter(c => c.id === 'elp-a' || c.id === 'elp-b');
      const k = JSON.stringify(cams.map(c => [c.id, c.live, c.empty]));
      if (k !== key) {  // rebuild only when a camera starts or stops; otherwise just swap the picture
        key = k; imgs = {};
        put(views, cams.map(c => {
          const img = c.live ? (imgs[c.id] = h('img', {alt: `${c.name}, live`})) : null;
          return h('figure', {cls: 'eye-view'}, img || h('div', {cls: 'eye-off'}, c.empty || 'Not streaming'),
            h('figcaption', {}, h('b', {}, c.name), ' ', c.live ? tag('real') : null));
        }));
      }
      for (const [id, img] of Object.entries(imgs)) {
        const next = new Image();
        next.onload = () => { img.src = next.src; };
        next.src = `/stream/${id}/main.jpg?t=${Date.now()}`;
      }
    } catch { /* the next look tries again */ }
    setTimeout(draw, 400);
  };
  draw();
}
