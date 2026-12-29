import {h, add, put, get, post, toast, colour, tag, status, num, millions} from './lib.js';
import {lossChart, spark, numbersTable} from './charts.js';
import {learned} from './results.js';
import {Stream, beatLine, ballLine} from './live.js';
import {flowDiagram, networkDiagram, portList, kindLegend, netWeights} from './diagrams.js';

export const ARCHIVE = 'http://localhost:8801';
const ROBOT = {fr3: 'FR3', so101: 'SO-101, our first arm'};

export async function policiesPage(root) {
  const [all, log] = await Promise.all([get('/api/policies'), get('/api/results')]);
  const withCurve = all.filter(p => p.curves && p.curves.step.length && !p.sample);
  let only = null, metric = 'loss';
  const chart = lossChart({series: withCurve, metric, only, onPick: pick, height: 430, label: 'Training loss, all policies'});
  const chips = h('div', {cls: 'chips'});
  const note = h('p', {cls: 'note'});
  const title = h('h2', {});
  const swap = h('div', {cls: 'seg', role: 'group', 'aria-label': 'What to plot'});
  function pick(id) { only = only === id ? null : id; show(); }
  function show() {
    chart.set({only, metric});
    put(title, metric === 'loss' ? (only ? withCurve.find(p => p.id === only).name : 'Loss while they trained') : 'How long they kept the ball, in tests');
    put(chips, withCurve.map(p => h('button', {cls: 'chip' + (only && only !== p.id ? ' off' : ''), 'aria-pressed': only === p.id, onclick: () => pick(p.id)},
      h('i', {cls: 'key', style: {background: colour(p)}}), p.name)),
      only ? h('button', {cls: 'chip all', onclick: () => { only = null; show(); }}, 'Show all') : null);
    put(swap, [['loss', 'Loss'], ['score', 'Test score']].map(([k, t]) => h('button', {cls: metric === k ? 'on' : '', 'aria-pressed': metric === k, onclick: () => { metric = k; show(); }}, t)));
    put(note, metric === 'loss' ? 'Smoothed. Small losses are stretched to stay readable (square-root scale). Different tasks: do not compare heights. How well they play is the test score.'
      : [...new Set(withCurve.map(p => (p.training || {}).score_label).filter(Boolean))].join('. ') + '.' +
        withCurve.map(p => (p.training || {}).score_note ? ` ${p.name}: ${p.training.score_note}.` : '').join(''));
  }
  add(root, h('div', {cls: 'page-head'}, h('h1', {}, 'Policies'), h('p', {cls: 'lead'}, 'The brains we train: what they see, what they do, and how training went.')));
  if (withCurve.length) {
    add(root, h('section', {cls: 'panel chart-panel'}, h('div', {cls: 'panel-head'}, title, swap), chips, chart.el, note, numbersTable(withCurve)));
    show();
  }
  learned(root, log.results.filter(r => r.area === 'policy'));
  const group = (name, list) => list.length ? [h('h2', {cls: 'group'}, name), h('div', {cls: 'cards'}, list.map(p => policyCard(p)))] : null;
  add(root, group('On the FR3', all.filter(p => p.robot === 'fr3')), group('Archive, from the SO-101', all.filter(p => p.robot !== 'fr3')));
}

function policyCard(p) {
  return h('a', {cls: 'card', href: '#policy-' + p.id},
    h('div', {cls: 'card-top'}, h('i', {cls: 'swatch', style: {background: p.colour ? colour(p) : 'transparent'}, 'data-none': p.colour ? null : ''}), h('h3', {}, p.name), status(p.status), p.sample ? h('span', {cls: 'tag tag-sample'}, 'sample') : null),
    p.flow ? flowDiagram(p.flow, {mini: true}) : null,
    h('p', {cls: 'card-line'}, p.one_line || p.broken),
    h('div', {cls: 'card-foot'}, spark(p) || h('span', {cls: 'quiet'}, 'Scripted, no training'),
      (p.results || [])[0] && !p.sample ? h('div', {cls: 'card-num'}, h('span', {}, h('b', {}, num(best(p).value), ' ', best(p).unit), tag(best(p).kind)), h('small', {}, best(p).label)) : null));
}
const best = p => p.results.find(r => r.kind === 'real') || p.results[0];

// The sim itself, on the policy's own page: the running policy, or the job while it trains.
function liveFilm(p, st, alive) {
  const job = !(st.policy && st.policy.id === p.id);
  const img = h('img', {alt: 'The sim, live', draggable: 'false'}), under = h('figcaption', {cls: 'film-live'});
  const stream = new Stream(img, job ? 'training' : 'front', 'main');
  const act = what => async () => { try { await post('/api/ball', {do: what}); } catch (e) { toast(e.message); } };
  const tick = async () => {
    if (!alive() || !img.isConnected) return stream.stop();
    const s = await get('/api/state').catch(() => null), run = s && s.policy && s.policy.id === p.id ? s.policy : null;
    put(under, job ? (s && s.training && s.training.id === p.id ? `Sim, live: training, ${Math.floor(100 * s.training.done)}% done` : 'Training has ended')
      : run ? [h('span', {}, `Sim, live, ${Math.floor(run.seconds)} s`), run.ball ? ballLine(run.ball) : null, beatLine(run.beats),
        run.ball ? h('div', {cls: 'ball-acts'}, h('button', {cls: 'btn', disabled: !run.ball.on, onclick: act('push')}, 'Push the ball'), h('button', {cls: 'btn', onclick: act('new')}, 'New ball')) : null]
        : 'The sim has stopped');
    setTimeout(tick, 600);
  };
  setTimeout(tick, 0);
  return h('figure', {cls: 'panel film live-film'}, img, under);
}

export async function policyPage(root, id, alive = () => true) {
  const all = await get('/api/policies');
  const p = all.find(x => x.id === id);
  if (!p) return add(root, h('div', {cls: 'page-head'}, h('h1', {}, 'No such policy'), h('a', {href: '#policies', cls: 'back'}, 'All policies')));
  const parent = all.find(x => x.id === p.parent);
  const ready = p.status === 'deployable';
  const why = {retired: 'Retired, kept for the record', training: 'Still training', trained: 'Not ready to run yet'}[p.status];
  const sec = (title, ...kids) => h('section', {cls: 'panel'}, title ? h('h2', {}, title) : null, kids);

  // 1 name, status, one line, Deploy
  add(root, h('a', {href: '#policies', cls: 'back'}, '← All policies'),
    h('div', {cls: 'policy-head'}, h('div', {}, h('div', {cls: 'policy-title'}, p.colour ? h('i', {cls: 'swatch big', style: {background: colour(p)}}) : null, h('h1', {}, p.name), status(p.status), p.sample ? h('span', {cls: 'tag tag-sample'}, 'sample') : null),
      h('p', {cls: 'lead'}, p.one_line), h('p', {cls: 'quiet'}, `${ROBOT[p.robot] || p.robot} · ${p.date || ''}`, p.sample ? ' · made by hand to show how a policy runs, not a result' : '',
        p.robot === 'so101' ? [' · ', h('a', {href: ARCHIVE, target: '_blank', rel: 'noreferrer'}, 'What we tried before ↗')] : null)),
    h('div', {cls: 'policy-act'}, h('button', {cls: 'btn primary', disabled: !ready, onclick: () => { sessionStorage.setItem('mode', 'sim'); location.hash = '#live/deploy/' + p.id; }}, 'Deploy'), ready ? null : h('span', {cls: 'quiet'}, why))));

  // 2 the sim if it runs there now, else the clip, or the curve while it trains
  const st = await get('/api/state').catch(() => ({}));
  if ((st.policy && st.policy.id === p.id) || (st.training && st.training.id === p.id && st.training.frame)) {
    add(root, liveFilm(p, st, alive));
  } else if (p.clip) {
    add(root, h('figure', {cls: 'panel film'}, h('video', {src: p.clip, controls: true, muted: true, loop: true, playsinline: true, autoplay: true, preload: 'metadata'}), h('figcaption', {}, p.clip_note || 'Clip')));
  } else if (p.curves && p.status === 'training') {
    add(root, sec('Training now', lossChart({series: [p], ghost: null, metric: 'loss', height: 300}).el));
  } else {
    add(root, h('div', {cls: 'panel film none'}, h('p', {cls: 'quiet'}, ready ? 'No clip yet. Watch it live: press Deploy.' : 'No clip was saved for this one.')));
  }

  // 3 explain like I'm five
  add(root, h('section', {cls: 'panel eli5'}, h('h2', {}, "Explain like I'm five"), h('p', {}, p.eli5),
    Object.keys(p.glossary || {}).length ? h('p', {cls: 'gloss'}, Object.entries(p.glossary).map(([k, v]) => h('span', {}, h('b', {}, k), ': ', v))) : null));

  // 4 block diagram
  add(root, sec('How it flows', flowDiagram(p.flow), kindLegend(), p.inputs && p.outputs ? portList(p) : null));

  // 5 loss curve, parent ghosted
  if (p.curves && p.curves.step.length) {
    let metric = 'loss';
    const c = lossChart({series: [p], ghost: parent && parent.curves ? parent : null, metric, height: 330, label: 'Training loss of ' + p.name});
    const hasScore = p.curves.score.some(x => x !== null);
    const seg = h('div', {cls: 'seg'});
    const show = () => {
      c.set({metric});
      put(seg, [['loss', 'Loss'], ['score', 'Test score']].map(([k, t]) => h('button', {cls: metric === k ? 'on' : '', 'aria-pressed': metric === k, onclick: () => { metric = k; show(); }}, t)));
    };
    add(root, h('section', {cls: 'panel chart-panel'}, h('div', {cls: 'panel-head'}, h('h2', {}, p.status === 'training' ? 'Loss so far' : 'Loss while it trained'), hasScore ? seg : null), c.el,
      h('p', {cls: 'note'}, 'Thick: smoothed. Thin: as logged.', parent && parent.curves ? ` Faded: ${parent.name}.` : '', ' The loss says how much it is still changing, not how good it is: see the test score.')));
    show();
  } else {
    add(root, sec('Loss curve', h('div', {cls: 'no-curve'}, h('span', {cls: 'flat-line'}), h('p', {cls: 'quiet'}, 'No training, so no curve. Someone wrote this one by hand.'))));
  }

  // 6 inside the network
  add(root, sec('What is inside', networkDiagram(p), p.network && p.network.length ? h('p', {cls: 'note'}, `${netWeights(p.network).toLocaleString('en-US')} learned numbers: ${p.network.map(l => l.size).join(' → ')}. Small enough to run anywhere.`) : null));

  // 7 what is different
  add(root, sec(parent ? ['What is different from ', parent.name] : 'What is new', h('ul', {cls: 'diff'}, (p.different || []).map(d => h('li', {}, d)))));

  // 8 results
  add(root, sec('Results', h('div', {cls: 'results'}, (p.results || []).map(r => h('div', {cls: 'result'}, h('span', {cls: 'result-n'}, num(r.value), h('small', {}, r.unit)), h('span', {cls: 'result-l'}, r.label), tag(r.kind)))),
    p.training ? h('p', {cls: 'note'}, `${p.training.algo}, ${millions(p.training.steps)} steps.`) : null));
  // 9 runs on the real arm (fr3/policies/<id>/runs.jsonl, written by the runner)
  if ((p.runs || []).length) add(root, sec('Runs on the real arm', h('table', {cls: 'runs'},
    h('thead', {}, h('tr', {}, ['When', 'Where', 'Kept the ball', 'Ran', 'Stopped because', 'Beats missed', 'Record'].map(x => h('th', {}, x)))),
    h('tbody', {}, p.runs.map(r => h('tr', {},
      h('td', {}, r.date), h('td', {}, r.target), h('td', {}, h('b', {}, `${num(r.kept_s)} s`)), h('td', {}, `${num(r.seconds)} s`),
      h('td', {}, r.why + (r.note ? ` (${r.note})` : '')), h('td', {}, `${r.missed} of ${r.beats}`), h('td', {}, h('code', {}, r.record || r.log)))))),
    h('p', {cls: 'note'}, 'Every real run, from the dropdown or the command line. Records and pictures stay on this computer, in out/.')));
  if (p.notes) add(root, h('details', {cls: 'fold panel'}, h('summary', {}, 'Long notes'), h('pre', {cls: 'notes'}, p.notes)));
}
