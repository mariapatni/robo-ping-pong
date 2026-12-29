import {h, add, put, get} from './lib.js';
import {markdown} from './md.js';

export async function rulesPage(root, alive) {
  const box = h('aside', {cls: 'panel checks'}, h('h2', {}, 'Right now'), h('p', {cls: 'quiet'}, 'Checking…'));
  const doc = h('article', {cls: 'panel rules'});
  add(root, h('div', {cls: 'page-head'}, h('h1', {}, 'Rules'), h('p', {cls: 'lead'}, 'For everyone and every agent who adds something here.')), h('div', {cls: 'rules-cols'}, doc, box));
  add(doc, markdown((await get('/api/rules')).markdown.replace(/^# .*\n/, '')));
  const look = async () => {
    if (!alive()) return;
    try {
      const rows = await get('/api/check'), bad = rows.filter(r => !r.ok).length, busy = rows.some(r => r.note);
      put(box, h('h2', {}, bad ? `${bad} to fix` : busy ? 'Checking…' : 'All good'),
        h('ul', {cls: 'check-list'}, rows.map(r => h('li', {cls: r.ok ? (r.note ? 'busy' : 'ok') : 'bad'}, h('i', {cls: 'mark-i', 'aria-label': r.ok ? 'pass' : 'fail'}), h('div', {}, h('b', {}, r.id), r.note ? h('small', {}, r.note) : null, r.problems.map(t => h('small', {}, t)))))),
        h('p', {cls: 'quiet'}, 'Same check as ', h('code', {}, 'python -m fr3.dash.check')));
      setTimeout(look, busy ? 1500 : 10000);
    } catch { setTimeout(look, 5000); }
  };
  look();
}
