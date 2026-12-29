// The results log: what we believe, across the whole stack.
import {h, add, put, get, tag} from './lib.js';
import {shoppingPage} from './shopping.js';

const AREAS = [['hardware', 'Hardware', 'The arm, the paddle, the cameras'], ['sim', 'Sim', 'The simulated arm'],
  ['network', 'Network', 'How the computer talks to the arm'], ['policy', 'Policies', 'The brains']];
const ROBOT = {fr3: 'FR3', so101: 'SO-101'};
const SAYS = {best: ['✓', 'best'], ok: ['○', 'works'], no: ['×', 'no']};
const CARRY = {yes: 'carries over to FR3', no: 'SO-101 only', unknown: 'FR3: not known'};
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const day = d => { const [, m, n] = String(d || '').split('-'); return m ? `${+n} ${MONTHS[m - 1]}` : ''; };
const href = a => a === 'policy' ? '#policies' : '#results-' + a;
let robot = 'all';  // the filter, kept while you look around

export async function resultsPage(root, area) {
  const log = await get('/api/results');
  const known = AREAS.find(a => a[0] === area && a[0] !== 'policy');
  const here = area === 'buy' ? 'buy' : known ? known[0] : '';
  const tabs = h('div', {cls: 'subnav'}, [['', 'Overview'], ...AREAS.slice(0, 3), ['buy', 'To buy']].map(([k, t]) => h('a', {href: k ? '#results-' + k : '#results', cls: here === k ? 'on' : ''}, t)));
  add(root, h('div', {cls: 'page-head'}, h('h1', {}, 'Results'), h('p', {cls: 'lead'}, here === 'buy' ? 'What the setup still needs, in the order it blocks us.' : known ? `What we learned: ${known[2].toLowerCase()}.` : 'What we learned so far, and what is still open.')), tabs);
  if (here === 'buy') return shoppingPage(root);
  if (known) areaPage(root, log, known[0]);
  else overview(root, log);
}

function overview(root, log) {
  const count = (a, s) => log.counts[a][s];
  add(root, h('div', {cls: 'areas'}, AREAS.map(([k, t, sub]) => h('a', {cls: 'area', href: href(k)}, h('h2', {}, t), h('p', {cls: 'quiet'}, sub),
    h('div', {cls: 'area-n'}, h('span', {}, h('b', {}, count(k, 'current')), 'learned'), h('span', {cls: count(k, 'open') ? 'open' : 'zero'}, h('b', {}, count(k, 'open')), 'open'),
      h('span', {cls: 'zero'}, h('b', {}, count(k, 'dead-end')), 'dead ends'))))));
  const open = log.results.filter(r => r.status === 'open');
  if (open.length) add(root, h('h2', {cls: 'group'}, 'Still to find out'), h('div', {cls: 'asks'}, open.map(r => h('a', {cls: 'ask', href: href(r.area)}, h('i', {'aria-hidden': 'true'}, '?'), h('div', {}, h('b', {}, r.title), h('small', {}, AREAS.find(a => a[0] === r.area)[1], ', ', ROBOT[r.robot]))))));
  const box = h('div');
  add(root, h('div', {cls: 'group-row'}, h('h2', {cls: 'group'}, 'Newest'), filter(() => show())), box);
  const show = () => put(box, timeline(pick(log.results.filter(r => r.status === 'current')).slice(0, 8), {area: true}));
  show();
}

function areaPage(root, log, area) {
  const all = log.results.filter(r => r.area === area), box = h('div');
  add(root, h('div', {cls: 'filter-row'}, filter(() => show())), box);
  const show = () => {
    const rows = pick(all), open = rows.filter(r => r.status === 'open'), rest = rows.filter(r => r.status !== 'open');
    put(box, open.length ? [h('h2', {cls: 'group first'}, 'Still to find out'), h('div', {cls: 'opens'}, open.map(r => openCard(r)))] : null,
      rest.length ? [h('h2', {cls: 'group'}, 'What we learned'), timeline(rest)] : h('p', {cls: 'quiet pad'}, 'Nothing here for this robot yet.'));
    const more = area === 'sim' ? log.more_evidence : [];
    if (more.length) add(box, h('h2', {cls: 'group'}, 'Tests not yet concluded'), more.map(b => h('details', {cls: 'panel fold'}, h('summary', {}, b.title), benchFigure(b))));
  };
  show();
}

// On the Policies page: the same log, for policies.
export function learned(root, rows) {
  if (!rows.length) return;
  const box = h('div'), more = h('button', {cls: 'btn slim', onclick: () => { all = true; show(); }}, 'Show all');
  let all = false;
  const show = () => put(box, timeline(all ? rows : rows.filter(r => r.status === 'current').slice(0, 3)), !all && rows.length > 3 ? h('p', {cls: 'more'}, (more.textContent = `Show all ${rows.length}`, more)) : null);
  add(root, h('h2', {cls: 'group'}, "What we've learned"), box);
  show();
}

const pick = rows => rows.filter(r => robot === 'all' || r.robot === robot);
function filter(redraw) {
  const seg = h('div', {cls: 'seg', role: 'group', 'aria-label': 'Which robot'});
  const draw = () => put(seg, [['all', 'Both robots'], ['fr3', 'FR3'], ['so101', 'SO-101']].map(([k, t]) => h('button', {cls: robot === k ? 'on' : '', 'aria-pressed': robot === k, onclick: () => { robot = k; draw(); redraw(); }}, t)));
  draw();
  return seg;
}

const tags = (r, area) => h('div', {cls: 'tags'}, h('span', {cls: 'tag robot-' + r.robot}, ROBOT[r.robot] || r.robot), tag(r.kind),
  r.robot === 'fr3' ? null : h('span', {cls: 'tag carry-' + r.carries_over}, CARRY[r.carries_over] || ''),
  area ? h('a', {cls: 'tag', href: href(r.area)}, AREAS.find(a => a[0] === r.area)[1]) : null);

function options(r) {
  if (!r.options.length) return null;
  const word = v => r.status === 'open' && v === 'ok' ? ['?', 'maybe'] : SAYS[v];
  return h('div', {cls: 'opts'}, r.options.map(o => {
    const [icon, says] = word(o.verdict);
    return h('div', {cls: `opt opt-${r.status === 'open' && o.verdict === 'ok' ? 'maybe' : o.verdict}`}, h('div', {cls: 'opt-top'}, h('i', {'aria-hidden': 'true'}, icon), says), h('b', {}, o.label), o.note ? h('small', {}, o.note) : null);
  }));
}
const photo = r => r.picture ? h('a', {cls: 'shot', href: r.picture, target: '_blank', rel: 'noreferrer'}, h('img', {src: r.picture, alt: r.title, loading: 'lazy', 'data-result': r.id})) : null;

function openCard(r) {
  return h('article', {cls: 'open-card', id: 'r-' + r.id}, photo(r), h('div', {cls: 'open-body'}, h('div', {cls: 'open-q'}, h('i', {'aria-hidden': 'true'}, '?'), h('h3', {}, r.title)), h('p', {}, r.why), options(r), tags(r), evidence(r)));
}

function timeline(rows, {area = false} = {}) {
  return h('div', {cls: 'log'}, rows.map(r => {
    const off = r.status === 'dead-end' || r.status === 'replaced';
    return h('article', {cls: 'entry' + (off ? ' off' : '') + (r.picture ? ' pic' : ''), id: 'r-' + r.id},
      h('time', {datetime: r.date}, day(r.date)), h('i', {cls: 'knot'}),
      h('div', {cls: 'entry-body'},
        off ? h('p', {cls: 'fate'}, r.status === 'dead-end' ? '× Dead end' : ['↻ Replaced', r.replaced_by ? [' by: ', r.replaced_by] : null]) : null,
        h('h3', {}, r.title), h('p', {cls: 'why'}, r.why), options(r), tags(r, area), evidence(r)),
      photo(r));
  }));
}

function evidence(r) {
  if (!r.evidence.length) return null;
  return h('details', {cls: 'fold'}, h('summary', {}, 'Evidence'), r.evidence.filter(e => e.bench).map(e => benchFigure(e.bench)),
    h('ul', {cls: 'refs'}, r.evidence.filter(e => !e.bench).map(e => h('li', {}, e.href ? h('a', {href: e.href, target: '_blank', rel: 'noreferrer'}, e.label, ' ↗') : e.label))));
}
function benchFigure(b) {
  return h('figure', {cls: 'bench'}, b.figure ? h('a', {href: b.figure, target: '_blank', rel: 'noreferrer'}, h('img', {src: b.figure, alt: b.answer || b.title, loading: 'lazy'})) : null,
    h('figcaption', {}, h('b', {}, b.question || b.title), h('p', {}, b.answer), b.assumes ? h('p', {cls: 'quiet'}, b.assumes) : null,
      (b.details || []).length ? h('details', {cls: 'fold'}, h('summary', {}, 'Details'), h('ul', {cls: 'refs'}, b.details.map(d => h('li', {}, d)))) : null));
}
