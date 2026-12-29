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
  {id: 'pic', label: 'Picture', sub: '1280 x 720, 80 fps', kind: 'sense'},
  {id: 'col', label: 'Ball network', sub: 'trained, 640 x 368', kind: 'think'},
  {id: 'blob', label: 'Best spot', sub: 'place, size, how sure', kind: 'think'},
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
  arrow('pic', 'col', 'pixels', -14); arrow('col', 'blob', 'heat map', -14); arrow('blob', 'rest'); arrow('blob', 'fly');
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

// Held-out frames (never trained on), 2026-12-06: out/fr3/eye/rig/model/compare.json (real)
const VERSUS = [
  {name: 'Ball network (trained today)', day: 93, blinds: 91, falses: 0, ms: '2.4'},
  {name: 'Colour, daylight settings + highlight', day: 58, blinds: 82, falses: 19, ms: '2.7'},
  {name: 'Colour, room-light settings (last night)', day: 11, blinds: 24, falses: 5, ms: '1.5'},
];

function versus() {
  const row = (label, v, bad) => h('div', {cls: 'eye-bar'}, h('span', {}, label),
    h('i', {style: {width: Math.max(v, 1) + '%', background: bad ? 'var(--bad)' : 'var(--s1)'}}), h('b', {}, v + '%'));
  return h('div', {cls: 'eye-versus'}, VERSUS.map(m => h('div', {cls: 'eye-vs'}, h('h3', {}, m.name, ' ', h('small', {cls: 'quiet'}, m.ms + ' ms a picture')),
    row('Found, daylight', m.day), row('Found, blinds closed', m.blinds), row('False ball, lamps, no ball in view', m.falses, true))));
}

const NUMBERS = [
  {label: 'Network: found on frames it never saw', value: '93% / 91%', kind: 'real', note: 'daylight / blinds closed'},
  {label: 'Network: false balls, 300 lamp-lit frames', value: '0', kind: 'real', note: 'a light it never trained on'},
  {label: 'Network time per picture', value: '2.4 ms', kind: 'real', note: 'CPU, OpenCV\u2019s ONNX engine; 12.5 ms per frame at 80 fps'},
  {label: 'Resting ball, drawn pictures', value: '1.4 mm', kind: 'sim', note: 'the paddle plane gives depth'},
  {label: 'Flying, one camera, drawn pictures', value: '8-14 mm', kind: 'sim', note: 'depth from size and fall'},
  {label: 'Flying, two cameras, drawn pictures', value: '0.3 mm', kind: 'sim', note: 'lines of sight cross; real calibration adds a few mm'},
  {label: 'Landing guess miss, full sim, two cameras', value: '9 mm', kind: 'sim', note: 'one camera: 14-23 mm'},
];

export async function eyePage(root, alive) {
  add(root, h('div', {cls: 'page-head'}, h('h1', {}, 'Ball eye'),
    h('p', {cls: 'lead'}, 'How the cameras find the orange ball: a small network trained on this room, in more than one light. Colour finding is the fallback.')));
  add(root, h('section', {cls: 'panel'}, h('h2', {}, 'From picture to ball'), pipeline(),
    h('p', {cls: 'eli5-text'}, 'Like a person who has seen this ball in this room a thousand times, in sun and in shade: it looks at the whole picture and says where the ball is, how big, and how sure it is. ' +
      'On the paddle, where it sits tells you how far away it is. In the air, one camera has to guess the distance from how big the ball looks; two cameras just see where their sight lines cross.')));
  add(root, h('section', {cls: 'panel'}, h('h2', {}, 'Network against colour, on frames none of them saw'), versus(),
    h('p', {cls: 'quiet'}, 'Held out: the last 15% of each recording, and all of a lamp-lit run with no ball in view. Real frames from Camera A, 2026-12-06.')));

  const views = h('div', {cls: 'eye-views'});
  add(root, h('section', {cls: 'panel'}, h('div', {cls: 'panel-head'}, h('h2', {}, 'Live, with what the tracker sees'), h('span', {cls: 'quiet'}, 'yellow ring: the blob it found · green outline: where it looks · white dot and cross: the filter’s ball and its landing')),
    views, h('p', {cls: 'quiet'}, 'Start it from tmux (it only reads the arm, never moves it): ', h('code', {}, '.venv/bin/python -m fr3.cams.flight --watch --cams a b'))));

  add(root, h('section', {cls: 'panel'}, h('h2', {}, 'The fallback: colour (and why it was not enough)'), colourChart(),
    h('p', {}, 'Lab splits a colour into lightness (L) and two colour axes: a (green to red) and b (blue to yellow). Orange is far up b; the red rubber is far up a; the table and the arm’s rings are lower on b. ' +
      'HSV would work too, but its hue wraps round at red, right where the rubber and the ball sit, and it mixes brightness into the colour. Inside a small window the threshold is picked for that window (Otsu), within the range measured in this room.'),
    h('p', {}, 'It works only for the light it was measured in. In daylight the ball\u2019s middle blows out to white and only an orange crescent passes; under lamps the table\u2019s wood and a poster pass too. That is why the network now leads.'),
    h('p', {cls: 'quiet'}, 'These colours: measured by hand from one frame under the room lights (real).')));

  add(root, h('section', {cls: 'panel'}, h('h2', {}, 'Then: where, resting or flying, and how far'), h('ol', {cls: 'eye-steps'},
    h('li', {}, h('b', {}, 'Look where it should be. '), 'A small window around where the filter expects the ball in this picture; if lost, a column above the paddle (the blade’s outline projected up to 70 cm). The arm and the room stay out.'),
    h('li', {}, h('b', {}, 'Take the surest spot. '), 'The network marks every 8 px how likely the ball is centred there, its exact place and its radius. The surest spot over 0.3 is the ball (0.35 when searching the whole picture from scratch).'),
    h('li', {}, h('b', {}, 'Resting or flying? '), 'Found outside the blade, or jumping between pictures, or two cameras say it is 3 cm up: flying. Flying but still on the paddle plane for five pictures: resting again.'),
    h('li', {}, h('b', {}, 'Depth. '), 'Resting: the line of sight meets the plane one ball radius above the face. Flying: the Kalman filter (the bounce policy’s own) blends each picture with where the ball should be by now, given gravity and air, and predicts where it comes down.'))));

  add(root, h('section', {cls: 'panel'}, h('h2', {}, 'How well it does'), h('div', {cls: 'eye-nums'},
    NUMBERS.map(n => h('div', {cls: 'eye-num'}, h('b', {}, n.value), h('span', {}, n.label, ' ', tag(n.kind)), h('small', {cls: 'quiet'}, n.note))))));

  add(root, h('details', {cls: 'fold panel'}, h('summary', {}, 'How the network was trained'),
    h('ol', {cls: 'eye-steps'},
      h('li', {}, h('b', {}, 'Recorded. '), 'Camera A, 10 pictures a second, while the ball was moved everywhere in the frame: daylight, then blinds closed (about 3,500 pictures).'),
      h('li', {}, h('b', {}, 'Labelled. '), 'A big pretrained detector (OWLv2, far too slow for the robot) and the colour finder each marked the ball; where they agreed, that was the label; where they disagreed, OWLv2 was right every time it was checked. Doubtful frames were left out.'),
      h('li', {}, h('b', {}, 'Relit at random. '), 'Every training picture got a different colour cast, exposure, contrast, saturation, noise and blur, and a quarter had the ball painted out, so it learned the ball, not the light, and the room without a ball.'),
      h('li', {}, h('b', {}, 'Tested on what it never saw. '), 'The last 15% of each recording, and a lamp-lit night run.')),
    h('p', {cls: 'quiet'}, 'Code: fr3/eye/train_rig.py. The pictures show the home and people: they stay on this Mac.')));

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
