// The next policy, before it is trained: what it will be, the clamper, the acceleration budget, and the reward
// it replaces. One proposal file: static/proposals/<id>.json (a plan, not a policy: no card, no dropdown).
import {h, s, add, get, tag, onWidth, put, textWidth} from './lib.js';
import {flowDiagram, kindLegend} from './diagrams.js';

const NOW = 'fr3-bounce7';

export async function nextPage(root) {
  const p = await get(`/static/proposals/${NOW}.json`);
  const sec = (title, ...kids) => h('section', {cls: 'panel'}, title ? h('h2', {}, title) : null, kids);
  const table = (t, cls = 'runs') => h('table', {cls},
    h('thead', {}, h('tr', {}, t.cols.map(c => h('th', {}, c)))),
    h('tbody', {}, t.rows.map(r => h('tr', {}, r.map((c, i) => h('td', {}, i ? c : h('b', {}, c)))))));
  const titled = (t, ...kids) => [h('h3', {cls: 'sub-h'}, t.label, ' ', t.kind ? tag(t.kind) : null), ...kids];

  add(root, h('div', {cls: 'policy-head'}, h('div', {},
    h('div', {cls: 'policy-title'}, h('h1', {}, p.name), h('span', {cls: 'status status-proposal'}, 'Proposal')),
    h('p', {cls: 'lead'}, p.one_line), h('p', {cls: 'quiet'}, `FR3 · ${p.date} · not trained yet: this page is the plan`))));

  const w = p.where;
  if (w) add(root, sec(w.title, h('p', {cls: 'quiet'}, w.updated),
    w.parts.map(x => [h('h3', {cls: 'sub-h'}, x.label), x.text ? h('p', {}, x.text) : null,
      x.items ? h('ul', {}, x.items.map(i => h('li', {}, i))) : null, x.table ? table(x.table) : null])));

  const j = p.training_log;
  if (j) add(root, sec('Training log: what I decided and why',
    h('p', {cls: 'quiet'}, j.intro, ' ', h('a', {href: '#policy/' + j.policy}, 'Loss curve and checks on the policy page.')),
    j.progress ? h('div', {cls: 'quiet'}, h('b', {}, `${j.progress.step.toLocaleString()} of ${j.progress.total.toLocaleString()} bounces`),
      ` · updated ${j.progress.updated}`, j.progress.eta ? ` · done about ${j.progress.eta}` : '', ` · a phase opens at ${j.progress.gate}`,
      h('div', {cls: 'meter'}, h('i', {style: {width: (100 * j.progress.step / j.progress.total).toFixed(1) + '%'}}))) : null,
    j.phases ? h('div', {cls: 'phase-grid'}, j.phases.map(ph => h('div', {cls: 'phase phase-' + ph.state},
      h('div', {cls: 'phase-head'}, h('b', {}, `${ph.n}. ${ph.name.replace(/^S\d /, '')}`), h('span', {cls: 'step-state'}, ph.state)),
      h('p', {cls: 'quiet'}, ph.aim, ' · opens ', ph.opens),
      h('div', {cls: 'phase-nums'}, [['planner', ph.planner], ['last check', ph.last], ['best', ph.best]].map(([k, v]) =>
        h('span', {}, h('b', {}, v == null ? '-' : v), h('small', {}, k)))),
      h('ul', {cls: 'phase-log'}, ph.decisions.length ? ph.decisions.map(e => h('li', {}, h('small', {}, e.when, ' '), h('b', {}, e.what), ' ', e.why))
        : h('li', {cls: 'quiet'}, 'No decisions yet'))))) : null,
    h('ol', {cls: 'steps'}, j.entries.slice().reverse().map(e => h('li', {cls: 'step-' + (e.state || 'done')},
      h('span', {cls: 'step-state'}, e.when), h('b', {}, e.what, ' ', e.kind ? tag(e.kind) : null), h('span', {}, e.why))))));

  add(root, h('section', {cls: 'panel eli5'}, h('h2', {}, "Explain like I'm five"), h('p', {}, p.eli5),
    h('p', {cls: 'gloss'}, Object.entries(p.glossary).map(([k, v]) => h('span', {}, h('b', {}, k), ': ', v)))));

  add(root, sec('How it will flow', flowDiagram(p.flow), kindLegend(),
    h('p', {cls: 'note'}, 'Pose and joint positions go in, the policy and planner make joint targets, the clamper cuts anything too fast, too hard or too low, and the keep-out guard checks what is left.')));

  // the clamper
  const c = p.clamper;
  add(root, sec('The clamper',
    h('div', {cls: 'clamp-rules'}, c.rules.map(r => h('div', {cls: 'clamp-rule'},
      h('span', {cls: 'clamp-n'}, r.n), h('div', {}, h('h3', {}, r.title), h('p', {}, r.text)),
      h('span', {cls: 'result-n'}, r.number, h('small', {}, r.unit))))),
    h('p', {cls: 'note'}, c.order, ' Code: ', h('code', {}, c.file), '.'),
    titled(c.check, table(c.check), h('p', {cls: 'note'}, c.check.note))));

  // acceleration
  const a = p.accel;
  add(root, sec('How hard should the arm work?',
    h('ul', {cls: 'diff'}, a.answer.map(t => h('li', {}, t))),
    h('div', {cls: 'results phys'}, a.physics.map(r => h('div', {cls: 'result'}, h('span', {cls: 'result-n'}, r.value, h('small', {}, r.unit)), h('span', {cls: 'result-l'}, r.label), tag(r.kind)))),
    h('p', {cls: 'note'}, a.physics_note),
    titled(a.sweep, bars(a.sweep), h('p', {cls: 'note'}, a.sweep.note)),
    titled(a.real, table(a.real)),
    a.speedrun ? titled(a.speedrun, table(a.speedrun), h('p', {cls: 'note'}, a.speedrun.note)) : null,
    titled(a.height, table(a.height), h('p', {cls: 'note'}, a.height.note))));

  // timing: bounce height vs the time to react
  const tm = p.timing;
  if (tm) add(root, sec('How much time does each bounce give us?',
    h('p', {}, tm.lead),
    h('div', {cls: 'results phys'}, tm.budget.map(r => h('div', {cls: 'result'}, h('span', {cls: 'result-n'}, r.value, h('small', {}, r.unit)), h('span', {cls: 'result-l'}, r.label), tag(r.kind)))),
    h('p', {cls: 'note'}, tm.budget_note),
    titled(tm.table, table(tm.table), h('p', {cls: 'note'}, tm.table_note)),
    h('ul', {cls: 'diff'}, tm.answer.map(t => h('li', {}, t)))));

  // the reward today
  const rn = p.reward_now;
  add(root, sec("Today's reward (Bounces 3 to 6)",
    h('p', {}, h('b', {}, 'Algorithm: '), rn.algo, '.'),
    h('p', {}, h('b', {}, 'What it sees: '), rn.inputs),
    h('p', {}, h('b', {}, 'What it does: '), rn.outputs),
    flowDiagram(rn.flow),
    h('table', {cls: 'runs reward-parts'},
      h('thead', {}, h('tr', {}, ['Part', 'Weight', 'What it scores', 'Versus what you thought'].map(x => h('th', {}, x)))),
      h('tbody', {}, rn.parts.map(r => h('tr', {cls: r.weight === 'not in it' ? 'missing' : null},
        h('td', {}, h('b', {}, r.what)), h('td', {}, r.weight), h('td', {}, r.says), h('td', {}, r.you))))),
    h('p', {cls: 'note'}, 'Each bounce: points x (1 - 0.8 x weighted flaws). Maximised over about 20 bounces ahead. Code: fr3/bounce/env.py.')));
  add(root, sec('Where it breaks down', h('div', {cls: 'breaks'}, rn.breaks.map(b => h('div', {cls: 'break'}, h('h3', {}, b.title, ' ', tag(b.kind)), h('p', {}, b.text))))));
  const rp = p.reward_next_parts;
  add(root, sec("Bounce 7's reward (proposed)", h('ul', {cls: 'diff'}, p.reward_next.map(r => h('li', {}, h('b', {}, r.what), h('br'), r.text))),
    rp ? titled(rp, table(rp, 'runs reward-parts')) : null));

  add(root, sec('Decisions for you', h('div', {cls: 'breaks'}, p.decisions.map(d => h('div', {cls: 'break decide'}, h('h3', {}, d.q), h('p', {}, d.text))))));
  add(root, sec('Steps', h('ol', {cls: 'steps'}, p.steps.map(x => h('li', {cls: 'step-' + x.state}, h('span', {cls: 'step-state'}, x.state), h('b', {}, x.t), h('span', {}, x.text))))));
}

// Plain horizontal bars, value printed at the end.
function bars(spec) {
  const el = h('div', {cls: 'bars'});
  onWidth(el, W => {
    const max = Math.max(...spec.bars.map(b => b.value), 1), rowH = 34, lab = Math.min(300, Math.max(...spec.bars.map(b => textWidth(b.label, 14))) + 16);
    const plot = W - lab - 60;
    put(el, s('svg', {width: W, height: spec.bars.length * rowH + 6, role: 'img', 'aria-label': spec.label},
      spec.bars.map((b, i) => {
        const y = i * rowH + 4, w = Math.max(2, plot * b.value / max);
        return [s('text', {x: lab - 10, y: y + 19, 'text-anchor': 'end', cls: 'bar-l'}, b.label),
          s('rect', {x: lab, y: y + 4, width: w, height: rowH - 12, rx: 5, cls: i ? 'bar' : 'bar bar-now'}),
          s('text', {x: lab + w + 8, y: y + 19, cls: 'bar-v'}, String(b.value) + ' ' + (i ? '' : spec.unit))];
      })));
  });
  return el;
}
