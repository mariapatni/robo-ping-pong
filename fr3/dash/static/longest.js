// Attempt the longest bounce: a timer, a Stop button, and the replay of how it ended, drawn from the log.
import {h, add, put, get, post, toast} from './lib.js';
import {arcsView} from './arcs.js';

const two = n => String(n).padStart(2, '0');
const clock = s => `${Math.floor(s / 3600)}:${two(Math.floor(s / 60) % 60)}:${two(Math.floor(s) % 60)}`;
const PHASE = {starting: 'Starting: cameras and arm', settle: 'Put the ball on the paddle', center: 'Put the ball on the paddle, then let go', bob: 'Bouncing', soft: 'Stopping'};

export function longestPage(root, alive) {
  const who = h('b');
  const big = h('div', {cls: 'lb-clock', role: 'timer'}, '0:00:00'), sub = h('p', {cls: 'lb-sub'}), bar = h('i', {cls: 'good'}), goal = h('p', {cls: 'quiet'});
  const side = h('section', {cls: 'panel lb-side'}), view = h('section', {cls: 'panel lb-view'}), past = h('section', {cls: 'panel'});
  add(root, h('div', {cls: 'page-head'}, h('h1', {}, 'Attempt the longest bounce'), h('p', {cls: 'lead'}, who, 'No time limit. It runs until you stop it or the ball falls off.')),
    h('section', {cls: 'panel lb-top'}, big, sub, h('div', {cls: 'gauge-bar'}, bar), goal), side, view, past);
  let S = null, person = false, zero = null, keySide = '', keyView = '', keyPast = '', sent = false, refused = '', wasOn = false, replay = false, shown = '', drawn = null, frozen = 0;

  async function load() {
    const d = await get('/api/longest?person=' + (person ? 1 : 0));
    if (!alive()) return;
    S = d;
    const L = d.live || {};
    if (d.running) { sent = false; wasOn = true; }
    else if (wasOn) { wasOn = false; replay = true; shown = ''; person = false; }
    // the timer runs here between answers, from the runner's own count and when it was written
    zero = d.running && L.streak_hits ? L.at - L.streak_s : null;
    if (zero === null) frozen = d.running ? 0 : d.attempts.length ? d.attempts[0].best_s : 0;
    draw();
  }
  async function loop() {
    while (alive()) {
      try { await load(); } catch (e) { sub.textContent = 'The dashboard is not answering. The run goes on without it.'; }
      await new Promise(r => setTimeout(r, 1000));
    }
  }
  const face = setInterval(() => {
    const s = Math.max(0, zero === null ? frozen : Date.now() / 1000 - zero);
    big.textContent = clock(s);
    if (S) bar.style.width = Math.min(100, 100 * s / S.goal_s) + '%';
  }, 200);

  function draw() {
    const run = S.running, L = S.live || {}, b = S.best, phase = run ? L.phase || 'starting' : null, last = S.attempts[0];
    who.textContent = `Runs ${S.policy}. `;
    big.classList.toggle('on', zero !== null);
    sub.textContent = run ? (phase === 'bob' ? `${(L.streak_hits || 0).toLocaleString('en-US')} hits in a row` : PHASE[phase] || phase)
      : last ? `Last attempt: ${last.best_hits.toLocaleString('en-US')} hits. Ended: ${last.why}.` : 'Ready when you are';
    goal.textContent = `Our best ${clock(b.best_s)}, ${b.best_hits.toLocaleString('en-US')} hits (${b.policy}). Record to beat ${clock(S.goal_s)} (Guinness, a person).`;

    const ks = JSON.stringify([!!run, S.rows, person, sent, refused, S.last && S.last.ended]);
    if (ks !== keySide) {
      keySide = ks;
      if (run) put(side, h('button', {cls: 'stop', onclick: async () => { try { await post('/api/stop'); toast('Stopping: the arm eases back to level'); } catch (e) { toast(e.message); } }}, h('i', {}), 'Stop'),
        h('p', {cls: 'quiet'}, 'If the ball comes to rest on the paddle, the arm tosses it again and the timer starts over.'));
      else {
        const ok = S.rows.every(r => r.ok);
        put(side, h('h2', {}, 'Before it starts'), h('ul', {cls: 'check-list big'}, S.rows.map(r => r.key === 'person'
          ? h('li', {cls: person ? 'ok' : 'bad'}, h('label', {cls: 'tick'}, h('input', {type: 'checkbox', checked: person, onchange: ev => { person = ev.target.checked; load().catch(e => toast(e.message)); }}), h('b', {}, r.text)))
          : h('li', {cls: r.ok ? 'ok' : r.state === 'running' ? 'busy' : 'bad'}, h('i', {cls: 'mark-i', 'aria-label': r.ok ? 'yes' : 'no'}), h('div', {}, h('b', {}, r.text), h('small', {}, r.state === 'running' ? 'Checking…' : r.ok && r.key !== 'disk' ? '' : r.why))))),
          h('button', {cls: 'btn primary huge', disabled: !ok || sent, onclick: async () => {
            sent = true; replay = false; refused = ''; draw();
            try { await post('/api/longest', {person}); } catch (e) { refused = e.message; }
            sent = false; load().catch(() => {});
          }}, sent ? 'Starting…' : 'Start the attempt'),
          h('p', {cls: 'quiet'}, 'The arm goes home and waits for the ball. Put it on the paddle, take your hand away, and it tosses it by itself. Keep the light in the room steady.'),
          refused ? h('p', {cls: 'flag bad'}, 'Not started. ' + refused) : null,
          S.last && S.last.code ? h('p', {cls: 'flag bad'}, `It did not run: ${S.last.why}`) : null);
      }
    }
    const pick = !run ? S.attempts.find(a => a.run === shown && a.replay) || S.attempts.find(a => a.replay) : null;
    const kv = run ? 'live' : pick ? pick.run : 'none';
    if (kv !== keyView) {
      keyView = kv;
      if (drawn) { drawn(); drawn = null; }
      if (run) {
        put(view, h('h2', {}, 'Replay'), h('p', {cls: 'quiet'}, 'No camera picture during a run, so the arm keeps the Mac to itself. The last 2 minutes are drawn here when it ends.'));
      } else if (pick) {
        const box = h('div', {}, h('p', {cls: 'quiet'}, 'Drawing it…'));
        put(view, h('h2', {}, 'How it ended'), h('p', {cls: 'quiet'}, `Attempt of ${pick.date.slice(5, 16)}, its last 2 minutes`), box);
        arcsView(box, pick.run, replay).then(f => { if (box.isConnected) drawn = f; else if (f) f(); }).catch(e => put(box, h('p', {cls: 'quiet'}, 'The replay did not load: ' + e.message)));
      } else put(view, h('h2', {}, 'Replay'), h('p', {cls: 'quiet'}, 'When an attempt ends, its last 2 minutes are drawn here: where the ball should have gone after each hit, and where it went.'));
    }
    const kp = JSON.stringify(S.attempts);
    if (kp !== keyPast) {
      keyPast = kp;
      put(past, h('h2', {}, 'Attempts'), S.attempts.length ? h('div', {cls: 'table-scroll'}, h('table', {cls: 'runs'}, h('thead', {}, h('tr', {}, ['When', 'Policy', 'Longest', 'Hits', 'Ended by', 'Replay'].map(t => h('th', {}, t)))),
        h('tbody', {}, S.attempts.map(a => h('tr', {}, h('td', {}, a.date.slice(5, 16)), h('td', {}, a.policy), h('td', {}, h('b', {}, clock(a.best_s || 0))), h('td', {}, (a.best_hits || 0).toLocaleString('en-US')), h('td', {}, a.why),
          h('td', {}, a.replay ? h('button', {cls: 'link', onclick: () => { shown = a.run; replay = true; draw(); view.scrollIntoView({behavior: 'smooth'}); }}, 'show') : null)))))) : h('p', {cls: 'quiet'}, 'None yet.'));
    }
  }
  loop();
  return () => { clearInterval(face); if (drawn) drawn(); };
}
