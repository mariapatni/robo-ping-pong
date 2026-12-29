// What a finished piece of work taught us, and the workflow it leaves for the next policy.
// The words live in static/lessons/<task>.json.
import {h, s, add, get, tag, onWidth, put, textWidth} from './lib.js';
import {flowDiagram} from './diagrams.js';

export async function lessonsPage(root) {
  const p = await get('/static/lessons/fr3-bounce.json');
  const sec = (title, ...kids) => h('section', {cls: 'panel'}, h('h2', {}, title), kids);

  add(root, h('div', {cls: 'page-head'}, h('h1', {}, p.name), h('p', {cls: 'lead'}, p.one_line), h('p', {cls: 'quiet'}, 'FR3 · updated ' + p.updated)));
  add(root, h('section', {cls: 'panel eli5'}, h('h2', {}, 'In short'), h('p', {}, p.short)));
  add(root, sec(p.real.title, rallyBars(p.real), h('p', {cls: 'note'}, p.real.note)));

  add(root, sec(p.needed.title, h('ol', {cls: 'lesson-list'}, p.needed.items.map((x, i) => h('li', {},
    h('span', {cls: 'clamp-n'}, i + 1), h('div', {}, h('h3', {}, x.title), h('p', {}, x.text)),
    h('span', {cls: 'lesson-by'}, x.by, ' ', tag(x.kind)))))));

  const w = p.workflow;
  add(root, sec(w.title, flowDiagram(p.flow),
    h('ol', {cls: 'lesson-list work'}, w.steps.map((x, i) => h('li', {},
      h('span', {cls: 'clamp-n'}, i + 1),
      h('div', {}, h('h3', {}, x.t), h('p', {}, x.text), h('p', {cls: 'quiet'}, 'Why: ', x.why)),
      h('div', {cls: 'gate'}, h('small', {}, 'Move on when'), h('b', {}, x.gate))))),
    h('h3', {cls: 'sub-h'}, w.stops_title), h('ul', {cls: 'diff'}, w.stops.map(t => h('li', {}, t)))));

  const v = p.versions;
  add(root, sec(v.title, h('div', {cls: 'table-scroll'}, h('table', {cls: 'runs versions'},
    h('thead', {}, h('tr', {}, v.cols.map(c => h('th', {}, c)))),
    h('tbody', {}, v.rows.map(r => h('tr', {}, r.map((c, i) => h('td', {}, i === 0 || i === 5 ? h('b', {}, c) : c))))))),
    h('p', {cls: 'note'}, v.note)));

  const m = p.model, col = (title, rows) => h('div', {}, h('h3', {cls: 'sub-h'}, title),
    h('dl', {cls: 'model-list'}, rows.map(([k, t]) => [h('dt', {}, k), h('dd', {}, t)])));
  add(root, sec(m.title, h('div', {cls: 'model-cols'}, col(m.yes_title, m.yes), col(m.no_title, m.no))));
  add(root, sec(p.open.title, h('ul', {cls: 'diff'}, p.open.items.map(t => h('li', {}, t))), h('p', {cls: 'note'}, p.sources, ' ',
    h('a', {href: '#results'}, 'Every conclusion is on the Results page.'))));
}

// One bar per version; a version that never ran on the arm says so instead of showing zero.
function rallyBars(spec) {
  const el = h('div', {cls: 'bars'});
  onWidth(el, W => {
    const max = Math.max(...spec.bars.map(b => b.value || 0)), rowH = 34, lab = Math.max(...spec.bars.map(b => textWidth(b.label, 14))) + 16;
    const plot = W - lab - 84;
    put(el, s('svg', {width: W, height: spec.bars.length * rowH + 6, role: 'img',
      'aria-label': spec.title + ': ' + spec.bars.map(b => `${b.label} ${b.value ?? 'not run'}`).join(', ')},
      spec.bars.map((b, i) => {
        const y = i * rowH + 4, ran = b.value !== null, w = b.value ? Math.max(2, plot * b.value / max) : 0;
        return [s('text', {x: lab - 10, y: y + 19, 'text-anchor': 'end', cls: 'bar-l'}, b.label),
          ran ? s('rect', {x: lab, y: y + 4, width: w, height: rowH - 12, rx: Math.min(5, w / 2), cls: b.now ? 'bar bar-now' : 'bar'}) : null,
          s('text', {x: lab + w + 8, y: y + 19, cls: ran ? 'bar-v' : 'bar-l'}, ran ? `${b.value}${b.now ? ' ' + spec.unit : ''}` : 'never ran on the arm')];
      })));
  });
  return el;
}
