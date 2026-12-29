// To buy: everything the setup still needs, in the order it blocks us. Data: /static/shopping.json.
// The "Got it" ticks live in this browser only (localStorage); the list itself is the file.
import {h, add, get} from './lib.js';

const KEY = 'fr3-shopping-got';
const load = () => { try { return new Set(JSON.parse(localStorage.getItem(KEY) || '[]')); } catch { return new Set(); } };
const save = s => { try { localStorage.setItem(KEY, JSON.stringify([...s])); } catch { /* private mode: ticks just don't stick */ } };
const id = (stage, it) => stage.id + ':' + it.name;
const money = v => '$' + Math.round(v).toLocaleString('en-US');

export async function shoppingPage(root) {
  const [data, log] = await Promise.all([get('/static/shopping.json'), get('/api/results')]);
  const res = Object.fromEntries(log.results.map(r => [r.id, r]));
  const why = k => res[k] ? h('a', {cls: 'quiet buy-why', href: res[k].area === 'policy' ? '#policies' : '#results-' + res[k].area}, 'Why: ' + res[k].title) : null;
  const got = load();
  const total = h('div', {cls: 'buy-total'});
  const sum = () => {
    let need = 0, left = 0, priced = 0, unpriced = 0;
    for (const st of data.stages) for (const it of st.items) {
      if (!it.must || st.id === 'later') continue;
      need++;
      if (got.has(id(st, it))) continue;
      left++;
      if (it.price != null) priced += it.price; else unpriced++;
    }
    total.replaceChildren(
      h('div', {}, h('b', {}, `${left} of ${need}`), h('span', {}, 'still to get before the first test')),
      h('div', {}, h('b', {}, priced ? money(priced) : '$0'), h('span', {}, `known prices${unpriced ? `, plus ${unpriced} not priced` : ''}`)),
      h('div', {}, h('b', {}, money(data.stages.find(s => s.id === 'later').items.reduce((a, it) => a + (it.price || 0), 0))), h('span', {}, 'later, for the computer by the robot')));
  };
  add(root, h('div', {cls: 'buy-head'}, total, h('p', {cls: 'quiet'}, data.note, ' Ticks are saved in this browser only.')));
  for (const st of data.stages) {
    const rows = st.items.map(it => {
      const k = id(st, it), box = h('input', {type: 'checkbox', id: 'buy-' + k.replace(/\W+/g, '-'), 'aria-label': 'Got it: ' + it.name});
      box.checked = got.has(k);
      const row = h('li', {cls: 'buy-item' + (box.checked ? ' got' : '') + (it.must ? '' : ' optional')},
        h('label', {cls: 'buy-tick'}, box),
        h('div', {cls: 'buy-what'},
          h('b', {}, it.name),
          h('span', {}, it.for),
          it.or ? h('span', {cls: 'quiet'}, 'Or: ' + it.or) : null,
          it.check ? h('span', {cls: 'quiet'}, it.check) : null,
          why(it.result)),
        h('div', {cls: 'buy-qty'}, it.qty, it.must ? null : h('small', {}, 'optional')),
        h('div', {cls: 'buy-price'}, it.price != null ? money(it.price) : '–', h('small', {}, it.price_kind)));
      box.addEventListener('change', () => {
        box.checked ? got.add(k) : got.delete(k);
        row.classList.toggle('got', box.checked);
        save(got); sum();
      });
      return row;
    });
    add(root, h('section', {cls: 'buy-stage buy-' + st.id}, h('div', {cls: 'buy-stage-head'}, h('h2', {cls: 'group'}, st.title), h('p', {cls: 'quiet'}, st.why)), h('ul', {cls: 'buy-list'}, rows)));
  }
  add(root, h('section', {cls: 'buy-stage'}, h('h2', {cls: 'group'}, 'Do not buy yet'),
    h('ul', {cls: 'buy-list'}, data.not_yet.map(n => h('li', {cls: 'buy-item wait'}, h('i', {'aria-hidden': 'true'}, '?'), h('div', {cls: 'buy-what'}, h('b', {}, n.name), h('span', {}, n.why), why(n.result)))))));
  sum();
}
