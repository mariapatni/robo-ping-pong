import {put, h, hideTip} from './lib.js';
import {livePage} from './live.js';
import {policiesPage, policyPage} from './policies.js';
import {resultsPage} from './results.js';
import {rulesPage} from './rules.js';
import {eyePage} from './eye.js';
import {nextPage} from './next.js';
import {lessonsPage} from './lessons.js';
import {longestPage} from './longest.js';

const root = document.getElementById('page');
let turn = 0, leave = null;

async function go() {
  const mine = ++turn, alive = () => mine === turn;
  const parts = decodeURIComponent(location.hash.slice(1) || 'live').split('/');
  if (parts[0] === 'experiments') return location.replace('#results');  // the old name
  const policy = parts[0].startsWith('policy-') ? parts[0].slice(7) : null;
  const area = parts[0].startsWith('results-') ? parts[0].slice(8) : null;
  const tab = policy ? 'policies' : area ? 'results' : ['live', 'longest', 'policies', 'next', 'lessons', 'results', 'eye', 'rules'].includes(parts[0]) ? parts[0] : 'live';
  if (leave) leave();
  leave = null;
  hideTip();
  document.querySelectorAll('#tabs a').forEach(a => a.classList.toggle('on', a.dataset.tab === tab));
  document.title = ({live: 'Live', longest: 'Longest bounce', policies: 'Policies', next: 'Next policy', lessons: 'Lessons', results: 'Results', eye: 'Ball eye', rules: 'Rules'})[tab] + ' · FR3 lab notebook';
  const page = h('div', {cls: 'page page-' + (policy ? 'policy' : tab)});
  put(root, page);
  scrollTo(0, 0);
  try {
    if (tab === 'live') leave = livePage(page, alive, parts.slice(1));
    else if (tab === 'longest') leave = longestPage(page, alive);
    else if (policy) await policyPage(page, policy, alive);
    else if (tab === 'policies') await policiesPage(page);
    else if (tab === 'next') await nextPage(page);
    else if (tab === 'lessons') await lessonsPage(page);
    else if (tab === 'results') await resultsPage(page, area);
    else if (tab === 'eye') await eyePage(page, alive);
    else await rulesPage(page, alive);
  } catch (e) {
    if (alive()) put(page, h('div', {cls: 'panel empty'}, h('p', {}, 'This page did not load.'), h('p', {cls: 'quiet'}, e.message)));
  }
}
addEventListener('hashchange', go);
go();
