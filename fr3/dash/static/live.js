import {h, s, add, put, get, post, toast} from './lib.js';
import {chainDiagram, flowDiagram} from './diagrams.js';
import {spark} from './charts.js';

const CAL = {uncalibrated: ['warn', 'Not calibrated'], running: ['busy', 'Calibrating'], passed: ['good', 'Calibrated'],
  failed: ['bad', 'Did not pass'], void: ['bad', 'Void, calibrate again']};

// Pulls one picture after another, and only while it is on screen.
export class Stream {
  constructor(img, id, size) { Object.assign(this, {img, id, size, n: -1, on: true, url: null}); this.run(); }
  stop() { this.on = false; if (this.url) URL.revokeObjectURL(this.url); }
  async run() {
    const nap = ms => new Promise(r => setTimeout(r, ms));
    while (this.on) {
      if (document.hidden) { await nap(400); continue; }
      try {
        const r = await fetch(`/stream/${this.id}/${this.size}.jpg?after=${this.n}`, {cache: 'no-store'});
        if (r.status === 200) {
          const url = URL.createObjectURL(await r.blob());
          this.n = r.headers.get('X-Frame') || -1;
          if (!this.on) return URL.revokeObjectURL(url);
          const old = this.url;
          this.img.src = this.url = url;
          this.img.classList.add('has');
          if (old) setTimeout(() => URL.revokeObjectURL(old), 200);
          await nap(this.size === 'main' ? 5 : 230);
        } else await nap(this.size === 'main' && r.status === 204 ? 60 : 300);
      } catch { await nap(1200); }
    }
  }
}

export function livePage(root, alive, arg) {
  const mode0 = ['sim', 'real'].includes(arg[0]) ? arg[0] : sessionStorage.getItem('mode') || 'sim';
  const L = {state: null, cams: [], mode: mode0, main: {sim: 'front', real: null}, streams: [], drawer: null, tiles: '', job: null, curve: null};
  const strip = h('div', {cls: 'strip'}), sw = h('div', {cls: 'mode', role: 'group', 'aria-label': 'Sim or real'}), pills = h('div', {cls: 'pills'});
  const hero = h('div', {cls: 'hero'}), thumbs = h('div', {cls: 'thumbs'}), now = h('div', {cls: 'now'}), acts = h('div', {cls: 'acts'});
  add(strip, sw, pills);
  add(root, h('div', {cls: 'live'}, strip, hero, h('div', {cls: 'side'}, thumbs, now, acts)));

  function drawMode() {
    put(sw, [['sim', 'Sim'], ['real', 'Real']].map(([k, t]) => h('button', {cls: L.mode === k ? 'on' : '', 'aria-pressed': L.mode === k, onclick: () => {
      L.mode = k;
      sessionStorage.setItem('mode', k);
      drawMode(); redraw();
    }}, t)));
  }
  const redraw = () => { L.tiles = lastStrip = lastActs = lastNow = ''; if (L.state) { drawStrip(); drawTiles(); drawNow(); drawActs(); } };

  let curveAt = 0;
  const tick = async () => {
    if (!alive()) return stopAll();
    try {
      const [st, cams] = await Promise.all([get('/api/state'), get('/api/cameras')]);
      const t = st.training;
      if (t && Date.now() - curveAt > 2500) {
        curveAt = Date.now();
        L.curve = await get('/api/curve?id=' + encodeURIComponent(t.id)).catch(() => null);
      }
      if (!alive()) return stopAll();
      // A job that has just started takes the big picture; after that the choice is yours.
      if (t && t.frame && L.job !== t.id) { L.job = t.id; L.main.sim = 'training'; }
      if (!t) { L.job = null; L.curve = null; }
      // A policy playing on loop in the sim (fr3.bounce.loop) takes the big picture once, when nothing is training.
      const loop = cams.find(c => isLoop(c) && c.live);
      if (loop && !t && !L.sawLoop) { L.sawLoop = true; L.main.sim = loop.id; }
      notice(st.hardware);
      L.state = st; L.cams = cams;
      drawStrip(); drawTiles(); drawNow(); drawActs();
      if (L.drawer) L.drawer.update();
    } catch (e) {
      put(pills, pill('bad', 'Dashboard', 'Not answering'));
      lastStrip = '';
    }
    setTimeout(tick, L.state && (L.state.calibration.status === 'running' || L.state.policy) ? 350 : 700);
  };
  const stopAll = () => { L.streams.forEach(x => x.stop()); L.streams = []; };
  L.refresh = async () => { L.state = await get('/api/state'); drawStrip(); drawNow(); drawActs(); if (L.drawer) L.drawer.update(); };

  // The robot and cameras are noticed by the dashboard itself (fr3/dash/hardware.py): say so when they come and go.
  const WHAT = {'robot on': 'Robot connected', 'robot off': 'Robot turned off', 'robot no-adapter': 'Robot network adapter unplugged',
    'robot starting': 'Robot starting up', 'robot elsewhere': 'Robot in use by another program', 'robot no-address': 'Robot adapter lost its address'};
  let seen = null;
  function notice(hw) {
    if (!hw) return;
    const evs = hw.events || [], newest = evs.length ? evs[0].t : 0;
    if (seen !== null) evs.filter(e => e.t > seen).reverse().forEach(e => { const t = words(e); if (t) toast(t); });
    seen = Math.max(seen || 0, newest);
  }
  function words(e) {
    if (WHAT[e.what]) return WHAT[e.what];
    const m = /^(elp-\w+) (plugged in|unplugged)$/.exec(e.what);
    if (m) return `${e.camera || m[1]} ${m[2]}`;
    if (e.what.startsWith('stream ') && e.what.endsWith(' started')) return 'Camera stream started';
    return null;
  }
  const hwKey = st => st.hardware ? [st.hardware.robot.stage, st.hardware.cameras.map(c => [c.present, c.streaming])] : null;
  function robotKind(st) {
    if (st.robot.connected) return 'good';
    const stage = st.hardware && st.hardware.robot.stage;
    return ['starting', 'elsewhere', 'no-address'].includes(stage) ? 'warn' : 'off';
  }
  function realCamPill(st) {
    const cams = st.hardware ? st.hardware.cameras : [], on = cams.find(c => c.streaming), there = cams.find(c => c.present);
    return on ? pill('good', 'Camera', on.name + ' live') : there ? pill('warn', 'Camera', there.name + ' plugged in, not streaming') : pill('off', 'Camera', 'Not plugged in');
  }

  function pill(kind, name, text) { return h('div', {cls: 'pill ' + kind}, h('i', {cls: 'lamp'}), h('span', {cls: 'pill-name'}, name), h('b', {}, text)); }
  let lastStrip = '';
  function drawStrip() {
    const st = L.state, [k, t] = CAL[st.calibration.status], sim = L.mode === 'sim';
    const key = JSON.stringify([L.mode, st.robot, hwKey(st), st.calibration.status, st.policy && st.policy.id, st.training && st.training.name, st.joints_deg]);
    if (key === lastStrip) return;
    lastStrip = key;
    const job = st.training && st.training.state === 'running' ? st.training.name : null;
    put(pills, pill(robotKind(st), 'Robot', st.robot.text),
      sim ? pill(k, 'Camera', t) : realCamPill(st),
      pill(sim && (st.policy || job) ? 'busy' : 'off', 'Running', sim ? (st.policy ? st.policy.name : job || 'Nothing') : 'Nothing'),
      sim && st.joints_deg ? h('div', {cls: 'joints', title: 'Joint angles, sim, in degrees'}, st.joints_deg.map((d, i) => h('span', {}, h('small', {}, 'J' + (i + 1)), h('b', {}, (Math.round(d) || 0) + '°')))) : null);
  }

  function badge(c) {
    if (c.kind === 'sim') return h('span', {cls: 'tag tag-sim'}, 'sim');
    if (c.kind === 'training') return h('span', {cls: 'tag tag-sim'}, 'sim, training');
    if (isLoop(c)) return h('span', {cls: 'tag tag-sim'}, c.live ? 'sim, on loop' : 'sim, stopped');
    if (c.kind === 'file' && c.live) return h('span', {cls: 'tag tag-real'}, 'live');
    return null;
  }
  const sentence = t => t ? t[0].toUpperCase() + t.slice(1) : '';
  const cameraIcon = w => s('svg', {viewBox: '0 0 64 44', width: w, 'aria-hidden': 'true'}, s('rect', {x: 3, y: 6, width: 42, height: 32, rx: 8, cls: 'ghost-line'}), s('path', {d: 'M45 18l14-7v22l-14-7', cls: 'ghost-line'}));
  const emptyTile = (c, big) => h('div', {cls: 'tile-empty'}, cameraIcon(big ? 108 : 46), h('span', {}, sentence(c.empty)));
  function notConnected() {
    const row = (ok, name, text) => h('li', {cls: ok ? 'ok' : 'wait'}, h('i', {cls: 'mark-i'}), h('div', {}, h('b', {}, name), h('small', {}, text)));
    return h('div', {cls: 'offline'}, s('svg', {viewBox: '0 0 200 170', width: 230, 'aria-hidden': 'true', cls: 'offline-arm'},
      s('path', {d: 'M14 156H186', cls: 'ghost-line'}), s('path', {d: 'M74 156v-16q0-8 8-8h28q8 0 8 8v16', cls: 'ghost-line'}), s('path', {d: 'M96 130L64 78 108 34 152 56', cls: 'ghost-arm'}), s('circle', {cx: 170, cy: 58, r: 15, cls: 'ghost-line'})),
      ...(L.state && L.state.robot.connected ? [h('h2', {}, 'No camera picture'), h('p', {}, 'The robot is here. Plug a camera in and its stream starts by itself.')]
        : [h('h2', {}, 'Robot not connected'), h('p', {}, 'Turn the FR3 on: the dashboard notices by itself, and its cameras and joints appear here.')]),
      h('ul', {cls: 'check-list'}, row(L.state && L.state.robot.connected, 'Robot', L.state ? L.state.robot.text : 'Not checked'),
        ...realCams().map(c => { const hw = hwCam(c.id); return row(c.live, c.name, c.live ? 'Live' : hw && hw.present ? 'Plugged in, not streaming' : hw ? 'Not plugged in' : sentence(c.empty)); })),
      startButton(), seenLately());
  }
  const hwCam = id => L.state && L.state.hardware ? L.state.hardware.cameras.find(c => c.id === id) : null;
  function startButton() {
    const cams = L.state && L.state.hardware ? L.state.hardware.cameras : [];
    if (!cams.some(c => c.present) || cams.some(c => c.streaming)) return null;
    return h('button', {cls: 'act primary start-cam', onclick: async () => { try { await post('/api/camera/start'); toast('Starting the camera'); } catch (e) { toast(e.message); } }},
      h('span', {}, h('b', {}, 'Start the camera'), h('small', {}, 'It was stopped by hand; it starts by itself when plugged in')));
  }
  function seenLately() {
    const evs = (L.state && L.state.hardware ? L.state.hardware.events : []).map(e => [e, words(e)]).filter(([, t]) => t).slice(0, 3);
    if (!evs.length) return null;
    const at = t => new Date(t * 1000).toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'});
    return h('p', {cls: 'quiet seen'}, 'Noticed: ', evs.map(([e, t]) => `${t} at ${at(e.t)}`).join(' · '));
  }
  // A file-backed view whose id starts with "sim-" is a sim picture (a policy on loop), not a camera in the room.
  const isLoop = c => c.kind === 'file' && String(c.id).startsWith('sim-');
  const realCams = () => L.cams.filter(c => (c.kind === 'real' || c.kind === 'file') && !isLoop(c));
  const simCams = () => L.cams.filter(c => c.kind === 'sim' || c.kind === 'training' || isLoop(c));

  function drawTiles() {
    const cams = L.mode === 'sim' ? simCams() : realCams(), any = cams.some(c => !c.empty);
    if (!cams.some(c => c.id === L.main[L.mode])) L.main[L.mode] = (cams.find(c => !c.empty) || cams.find(c => c.id === 'front') || cams[0] || {}).id;
    const key = JSON.stringify([L.mode, L.main[L.mode], cams.map(c => [c.id, c.name, c.empty, c.kind, c.live, c.note]),
      L.mode === 'real' && L.state ? [L.state.robot, hwKey(L.state), (L.state.hardware || {events: []}).events.map(e => e.t)] : null]);
    if (key === L.tiles) return;
    L.tiles = key;
    stopAll();
    const view = (c, big) => {
      if (c.empty) return emptyTile(c, big);
      const img = h('img', {alt: `${c.name} camera`, draggable: 'false', cls: c.kind === 'file' ? 'whole' : null});
      L.streams.push(new Stream(img, c.id, big ? 'main' : 'thumb'));
      return img;
    };
    if (L.mode === 'real') return drawPair(cams, any, view);
    hero.classList.remove('pair-hero');
    const offline = false;
    const m = cams.find(c => c.id === L.main[L.mode]);
    hero.classList.toggle('is-offline', offline);
    if (offline) put(hero, notConnected());
    else if (m) put(hero, view(m, true), h('div', {cls: 'plate'}, h('b', {}, m.name), badge(m), m.note ? h('span', {cls: 'plate-note'}, m.note) : null));
    thumbs.classList.toggle('one', L.mode === 'real');
    put(thumbs, cams.filter(c => offline || c !== m).map(c => h('button', {cls: 'thumb', title: 'Show ' + c.name + ' large', disabled: offline, onclick: () => { L.main[L.mode] = c.id; drawTiles(); }},
      view(c, false), h('span', {cls: 'plate small'}, h('b', {}, c.name), c.kind === 'sim' ? null : badge(c), c.kind === 'file' ? h('span', {cls: 'plate-note'}, c.note) : null))));
  }

  // Real side: Camera A and Camera B always have their own panel, side by side. A camera that is not streaming keeps
  // its panel, blank, saying why. The robot and camera check list sits beside them when nothing streams.
  const PAIR = [['elp-a', 'Camera A'], ['elp-b', 'Camera B']];
  function drawPair(cams, any, view) {
    hero.classList.add('pair-hero');
    hero.classList.remove('is-offline');
    const why = c => {
      const hw = hwCam(c.id);
      return hw && hw.present ? 'Plugged in, not streaming' : hw ? 'Not plugged in' : sentence(c.empty) || 'No picture yet';
    };
    put(hero, h('div', {cls: 'cam-pair'}, PAIR.map(([id, name]) => {
      const c = cams.find(x => x.id === id) || {id, name, empty: 'Not set up in cameras.json', kind: 'file'};
      return h('div', {cls: 'cam-slot' + (c.empty ? ' off' : '')},
        c.empty ? h('div', {cls: 'tile-empty'}, cameraIcon(64), h('span', {}, why(c))) : view(c, true),
        h('div', {cls: 'plate'}, h('b', {}, c.name || name), c.empty ? h('span', {cls: 'tag'}, 'off') : badge(c)));
    })));
    const rest = cams.filter(c => !PAIR.some(([id]) => id === c.id));
    thumbs.classList.add('one');
    put(thumbs, !any ? notConnected() : rest.map(c => h('div', {cls: 'thumb'}, view(c, false),
      h('span', {cls: 'plate small'}, h('b', {}, c.name), badge(c), c.note ? h('span', {cls: 'plate-note'}, c.note) : null))));
  }

  // What is running in the sim: the job in training, the policy deployed, or nothing.
  let lastNow = '';
  function drawNow() {
    const st = L.state, t = st.training, c = L.curve;
    const key = JSON.stringify([L.mode, t && [t.id, t.state, Math.round(t.done * 400), t.eta_s && Math.round(t.eta_s / 5)], c && c.step.length, st.policy && [st.policy.id, Math.floor(st.policy.seconds), st.policy.ball && [st.policy.ball.on, st.policy.ball.drops]]]);
    if (key === lastNow) return;
    lastNow = key;
    if (L.mode === 'real') return put(now);
    put(now, t ? jobCard(t, c) : null, st.policy ? stopCard(st) : null,
      !t && !st.policy ? h('div', {cls: 'idle'}, h('i', {cls: 'lamp'}), h('div', {}, h('b', {}, 'The sim is idle'), h('small', {}, 'Nothing is training or running.'))) : null);
  }
  function jobCard(t, c) {
    const left = t.state === 'stalled' ? `No sign of life for ${took(t.quiet_s)}` : t.eta_s ? `about ${took(t.eta_s)} left` : 'just started';
    return h('a', {cls: 'job ' + t.state, href: '#policy-' + t.id}, h('small', {}, t.state === 'stalled' ? 'Training stalled' : 'Training now'), h('div', {cls: 'job-name'}, h('b', {}, t.name), t.sample ? h('span', {cls: 'tag tag-sample'}, 'sample') : null),
      h('div', {cls: 'bar', role: 'progressbar', 'aria-valuenow': Math.round(t.done * 100), 'aria-valuemin': 0, 'aria-valuemax': 100}, h('i', {style: {width: (100 * t.done).toFixed(1) + '%'}})),
      h('div', {cls: 'job-foot'}, h('span', {}, Math.floor(t.done * 100) + '%'), h('span', {}, left)),
      c && c.step.length > 1 ? h('div', {cls: 'job-curve'}, spark({curves: c, colour: null, ink: true}, 308, 66), h('small', {}, `loss ${c.loss[c.loss.length - 1].toFixed(3)}`)) : null);
  }
  const took = x => x < 90 ? `${Math.max(1, Math.round(x))} s` : x < 5400 ? `${Math.round(x / 60)} min` : `${(x / 3600).toFixed(1)} h`;

  let lastActs = '';
  function drawActs() {
    const st = L.state, cal = st.calibration, real = L.mode === 'real';
    const rc = st.real_calibration || {}, rr = rc.running;
    const key = JSON.stringify([L.mode, cal.status, cal.views, st.policy && st.policy.id, rr && [rr.phase, rr.poses_done], rc.newest]);
    if (key === lastActs) return;
    lastActs = key;
    const calText = real ? realCalText(rc) : {uncalibrated: 'Find where the camera is', running: `View ${cal.views} of ${cal.total}`, passed: 'Done for this session', failed: 'Try again', void: 'Needed again'}[cal.status];
    const done = !real && cal.status === 'passed';
    put(acts, h('button', {cls: 'act' + (real || done || st.policy ? '' : ' primary'), onclick: () => open('calibrate')}, iconTarget(), h('span', {}, h('b', {}, 'Calibrate'), h('small', {}, calText)), done ? h('i', {cls: 'act-ok', 'aria-label': 'done'}, '✓') : null),
      !real && st.policy ? null : h('button', {cls: 'act' + (done ? ' primary' : ''), onclick: () => open('deploy')}, real && !st.robot.connected ? iconLock() : iconPlay(), h('span', {}, h('b', {}, 'Deploy a policy'), h('small', {}, real ? (st.robot.connected ? 'Robot connected: choose a policy' : 'Locked until the robot is here') : 'Choose what the arm does'))));
  }
  function realCalText(rc) {
    const r = rc.running;
    if (r) return r.poses_total ? `Pose ${r.poses_done} of ${r.poses_total}` : 'Calibrating…';
    const n = rc.newest || {}, cams = Object.values(n);
    if (!cams.length) return 'Not calibrated yet';
    const when = cams.map(c => c.made || '').sort().pop().slice(5, 16).replace('-', '/');
    return `${cams.every(c => c.pass) ? 'Passed' : 'Did not pass'} ${when}`;
  }
  function stopCard(st) {
    return h('div', {cls: 'running'}, h('div', {}, h('small', {}, `Running in ${st.policy.target}, ${Math.floor(st.policy.seconds)} s`), h('b', {}, st.policy.name)), beatLine(st.policy.beats), ballBox(st.policy), stopButton());
  }
  function ballBox(p) {
    if (!p.ball) return null;
    const go = what => async () => { try { await post('/api/ball', {do: what}); await L.refresh(); } catch (e) { toast(e.message); } };
    return h('div', {cls: 'ball-box'}, ballLine(p.ball), p.target === 'sim' ? h('div', {cls: 'ball-acts'},
      h('button', {cls: 'btn', disabled: !p.ball.on, onclick: go('push')}, 'Push the ball'), h('button', {cls: 'btn', onclick: go('new')}, 'New ball')) : null);
  }
  function stopButton() {
    return h('button', {cls: 'stop', onclick: async () => { try { await post('/api/stop'); await L.refresh(); } catch (e) { toast(e.message); } }}, h('i', {}), 'Stop');
  }

  function open(which, id) {
    close();
    L.drawer = which === 'calibrate' ? calibrateDrawer(L, close) : deployDrawer(L, close, id, stopButton);
    document.getElementById('drawer-root').append(L.drawer.el);
    document.body.classList.add('drawer-open');
    L.drawer.update();
  }
  function close() {
    document.getElementById('drawer-root').replaceChildren();
    document.body.classList.remove('drawer-open');
    L.drawer = null;
    if (location.hash !== '#live') history.replaceState(null, '', '#live');
  }
  const esc = ev => { if (ev.key === 'Escape' && L.drawer) close(); };
  addEventListener('keydown', esc);
  drawMode();
  tick().then(() => { if (arg[0] === 'calibrate' || arg[0] === 'deploy') open(arg[0], arg[1]); });
  return () => { stopAll(); removeEventListener('keydown', esc); document.getElementById('drawer-root').replaceChildren(); document.body.classList.remove('drawer-open'); };
}

// How long it thinks against the beat it must keep, and the ball it is minding.
export function beatLine(b) {
  if (!b) return null;
  const ms = x => x == null ? '…' : x < 10 ? x.toFixed(1) : Math.round(x);
  const cell = (n, unit, t) => h('div', {}, h('b', {}, n, h('small', {}, ' ' + unit)), h('span', {}, t));
  return h('div', {cls: 'beats'}, cell(ms(b.think_ms), 'ms', 'thinking'), cell(ms(b.every_ms), 'ms', 'between answers'), cell(b.missed, '', b.missed === 1 ? 'missed beat' : 'missed beats'));
}
export const ballLine = b => h('p', {cls: 'ball-line'}, h('i', {cls: 'ball-dot' + (b.on ? ' on' : '')}),
  b.on ? `On the paddle for ${Math.floor(b.s)} s, ${b.off_mm} mm from the centre` : 'No ball on the paddle', b.drops ? ` · dropped ${b.drops === 1 ? 'once' : b.drops + ' times'}` : '');

const iconTarget = () => s('svg', {viewBox: '0 0 32 32', width: 34, height: 34, 'aria-hidden': 'true', cls: 'ico'}, s('path', {d: 'M3 11V5a2 2 0 0 1 2-2h6M21 3h6a2 2 0 0 1 2 2v6M29 21v6a2 2 0 0 1-2 2h-6M11 29H5a2 2 0 0 1-2-2v-6'}), s('rect', {x: 10, y: 10, width: 12, height: 12, rx: 2}));
const iconLock = () => s('svg', {viewBox: '0 0 32 32', width: 34, height: 34, 'aria-hidden': 'true', cls: 'ico'}, s('rect', {x: 6, y: 14, width: 20, height: 14, rx: 3}), s('path', {d: 'M10.5 14v-4a5.5 5.5 0 0 1 11 0v4'}));
const iconPlay = () => s('svg', {viewBox: '0 0 32 32', width: 34, height: 34, 'aria-hidden': 'true', cls: 'ico'}, s('path', {d: 'M9 5.5v21L26 16z'}));
const lock = () => s('svg', {viewBox: '0 0 16 16', width: 14, height: 14, 'aria-hidden': 'true', cls: 'lock'}, s('rect', {x: 2.5, y: 7, width: 11, height: 7.5, rx: 2}), s('path', {d: 'M5 7V5a3 3 0 0 1 6 0v2'}));

function shell(title, sub, close) {
  const body = h('div', {cls: 'drawer-body'});
  const el = h('aside', {cls: 'drawer', role: 'dialog', 'aria-label': title}, h('header', {}, h('div', {}, h('h2', {}, title), h('p', {}, sub)), h('button', {cls: 'close', 'aria-label': 'Close', onclick: close}, '×')), body);
  return {el, body};
}

// -- Calibrate -------------------------------------------------------------------------

function calibrateDrawer(L, close) {
  const {el, body} = shell('Calibrate', 'Every session starts here: the camera may have moved.', close);
  let target = L.mode, last = '', form = null, person = false, find = false;
  const cal = () => L.state.calibration;
  const act = (fn) => async () => { try { await fn(); await L.refresh(); } catch (e) { toast(e.message); } };

  function update() {
    const c = cal();
    // While someone is typing in the form, leave it alone.
    const key = JSON.stringify([target, c.status, c.step, c.views, c.skipped, c.result, c.why, c.settings, L.state.model,
      target === 'real' ? [L.state.real_calibration, person, find] : null]);
    if (key === last) return;
    const typing = form && form.contains(document.activeElement) && document.activeElement.tagName === 'INPUT';
    if (typing && last && JSON.parse(last)[1] === c.status) return;
    last = key;
    const look = c.status === 'running' ? 'looking' : c.status === 'passed' ? 'found' : 'unknown';
    const stage = c.status === 'running' ? (c.step === 'solve' ? 2 : 1) : c.status === 'passed' ? 4 : c.status === 'failed' ? 3 : 0;
    put(body, seg(), target === 'real' ? realPanel(L.state.real_calibration || {}) : [
      h('div', {cls: 'chain-box'}, chainDiagram(look)),
      h('ol', {cls: 'steps'}, ['Marker', 'Look', 'Solve', 'Result'].map((t, i) => h('li', {cls: i < stage ? 'done' : i === stage ? 'now' : ''}, h('i', {}, i < stage ? '✓' : i + 1), t))),
      c.status === 'running' ? running(c) : c.status === 'passed' || c.status === 'failed' ? [result(c), settings(c)] : settings(c),
      foot(c)]);
  }
  const seg = () => h('div', {cls: 'seg wide'}, h('button', {cls: target === 'sim' ? 'on' : '', onclick: () => { target = 'sim'; update(); }}, 'Sim'),
    h('button', {cls: target === 'real' ? 'on' : '', onclick: () => { target = 'real'; update(); }}, lock(), 'Real robot'));

  // The real arm: fr3.cams.stereo_calib (both cameras) or fr3.cams.calibrate (one), started and watched by the server.
  function realPanel(rc) {
    const r = rc.running, rows = rc.checklist || [];
    const n = rc.newest || {}, names = {'elp-a': 'Camera A', 'elp-b': 'Camera B'};
    const camLine = ([lab, c]) => h('li', {cls: c.pass ? 'ok' : 'bad'}, h('i', {cls: 'mark-i', 'aria-label': c.pass ? 'passed' : 'did not pass'}),
      h('div', {}, h('b', {}, names[lab] || lab), h('small', {}, `${c.pass ? 'Passed' : 'Did not pass'} ${(c.made || '').slice(5, 16)}`
        + (c.px != null ? ` · ${c.px.toFixed(2)} px, ${c.mm.toFixed(1)} mm on poses it had not seen` : ''))));
    const gap = Object.values(n).map(c => c.gap_mm).find(g => g != null);
    const now = h('div', {}, h('h3', {}, 'Now'), h('ul', {cls: 'check-list'}, Object.entries(n).map(camLine)),
      gap != null ? h('p', {cls: 'quiet'}, `The two cameras' lines of sight to the same tag pass ${gap.toFixed(1)} mm apart (limit 5 mm).`) : null);
    if (r) {
      const of = r.poses_total || 25, pct = Math.min(100, 100 * r.poses_done / of);
      return h('div', {cls: 'progress'}, h('p', {cls: 'big-line'}, r.mine ? (r.poses_total ? `Pose ${r.poses_done} of ${r.poses_total}` : 'Starting…') : 'Calibrating'),
        h('div', {cls: 'gauge-bar'}, h('i', {cls: 'good', style: {width: pct + '%'}})),
        h('p', {cls: 'quiet'}, `${r.phase[0].toUpperCase() + r.phase.slice(1)}.` + (r.cameras_used ? ` ${r.cameras_used.join(' and ')}, on auto exposure until it ends.` : '')),
        r.tail && r.tail.length ? h('pre', {cls: 'log-tail'}, r.tail.join('\n')) : null,
        h('button', {cls: 'stop', onclick: act(() => post('/api/calibrate/stop'))}, h('i', {}), 'Stop'));
    }
    const allOk = rows.every(x => x.key === 'person' ? person : x.ok);
    const last = rc.last;
    return [
      last ? h('div', {cls: 'verdict ' + (last.pass ? 'good' : 'bad')}, h('i', {}, last.pass ? '✓' : '×'),
        h('div', {}, h('b', {}, last.pass ? 'Passed' : 'Did not pass'), h('small', {}, `${last.why} · ${Math.round(last.seconds / 60)} min`)), h('span', {cls: 'tag tag-real'}, 'real')) : null,
      Object.keys(n).length ? now : h('p', {cls: 'quiet'}, 'No real calibration yet.'),
      h('h3', {}, 'Before the arm moves'),
      h('ul', {cls: 'check-list big'}, rows.map(x => {
        if (x.key === 'person') return h('li', {cls: person ? 'ok' : 'bad'}, h('label', {cls: 'tick'}, h('input', {type: 'checkbox', checked: person, onchange: ev => { person = ev.target.checked; update(); }}), h('b', {}, x.text)));
        return h('li', {cls: x.ok ? 'ok' : 'bad'}, h('i', {cls: 'mark-i', 'aria-label': x.ok ? 'yes' : 'no'}), h('div', {}, h('b', {}, x.text), h('small', {}, x.why)));
      })),
      h('label', {cls: 'tick'}, h('input', {type: 'checkbox', checked: find, onchange: ev => { find = ev.target.checked; update(); }}),
        h('span', {}, 'A camera was moved or turned a lot: search for it first')),
      h('button', {cls: 'btn primary huge', disabled: !allOk, onclick: act(async () => { await post('/api/calibrate', {target: 'real', person, find}); person = false; })},
        allOk ? null : lock(), 'Calibrate on the robot'),
      h('p', {cls: 'quiet'}, 'The arm shows the paddle tags to every camera plugged in, about 25 poses at 45°/s, about 5 minutes. '
        + 'The cameras use auto exposure while it runs and go back to their own setting after. Stop halts the arm at once.')];
  }

  function settings(c) {
    const st = c.settings, passed = c.status === 'passed' || c.status === 'failed';
    const send = async (patch) => {
      try { await post('/api/settings', {...cal().settings, ...patch}); await L.refresh(); } catch (e) { toast(e.message); }
    };
    const field = (label, input) => h('label', {cls: 'field'}, h('span', {}, label), input);
    const sel = (val, opts, key) => h('select', {onchange: ev => send({[key]: ev.target.value})}, opts.map(([v, t]) => h('option', {value: v, selected: v === val}, t)));
    const fid = h('input', {type: 'number', min: 0, step: 1, value: st.id, onchange: ev => send({id: ev.target.value})});
    const fsize = h('input', {type: 'number', min: 20, max: 400, step: 0.5, value: st.size_mm, onchange: ev => send({size_mm: ev.target.value})});
    const fsettle = h('input', {type: 'number', min: 0, max: 10, step: 0.1, value: st.settle_s, title: 'How long the arm rests at each spot before the picture. 0 = no rest.',
      onchange: ev => send({settle_s: ev.target.value})});
    form = h('div', {cls: 'form'},
      field('Marker', sel(st.family, L.state.families.map(f => [f, f]), 'family')), field('Number on it', fid), field('Size, mm', fsize),
      field('Mounted on', sel(st.mount, Object.entries(L.state.mounts), 'mount')),
      field('Camera', sel(st.camera, L.cams.filter(x => x.kind === 'sim').map(x => [x.id, x.name]), 'camera')),
      field('Settle time, s', fsettle));
    return [c.status === 'void' || c.status === 'failed' ? h('p', {cls: 'flag bad'}, c.status === 'void' ? ['Void. ', c.why, '.'] : c.why) : null,
      form, passed ? h('p', {cls: 'quiet'}, 'Changing the marker, its mount or the camera voids the calibration. Settle time does not.') : null,
      h('button', {cls: 'btn ' + (c.status === 'passed' ? '' : 'primary'), disabled: !L.state.model || !!L.state.policy,
        onclick: act(async () => { if (document.activeElement) document.activeElement.blur(); await new Promise(r => setTimeout(r, 120)); await post('/api/calibrate', {target: 'sim'}); })},
      !L.state.model ? 'Sim model not built yet' : L.state.policy ? 'Stop the policy first' : c.status === 'uncalibrated' ? 'Start' : 'Calibrate again')];
  }
  function running(c) {
    return h('div', {cls: 'progress'}, h('p', {cls: 'big-line'}, c.step === 'plan' ? 'Choosing poses…' : c.step === 'solve' ? 'Solving…' : `View ${c.views} of ${c.total}`),
      h('div', {cls: 'dots', 'aria-hidden': 'true'}, Array.from({length: c.total || 18}, (_, i) => h('i', {cls: i < c.views ? 'on' : i === c.views && c.step === 'look' ? 'now' : ''}))),
      h('p', {cls: 'quiet'}, 'The arm shows the marker to the camera from many sides.' + (c.skipped ? ` ${c.skipped} skipped: the marker was hidden.` : '')),
      h('button', {cls: 'btn', onclick: act(() => post('/api/calibrate/stop'))}, 'Stop'));
  }
  function result(c) {
    const r = c.result, gauge = (name, v, lim, unit) => h('div', {cls: 'gauge'}, h('div', {cls: 'gauge-n'}, v.toFixed(v < 10 ? 2 : 0), h('small', {}, unit)), h('div', {cls: 'gauge-bar'}, h('i', {cls: v < lim ? 'good' : 'bad', style: {width: Math.min(100, 100 * v / lim) + '%'}})), h('small', {}, `${name}, limit ${lim} ${unit}`));
    if (!r) return null;
    return h('div', {cls: 'result-box'}, h('div', {cls: 'verdict ' + (r.pass ? 'good' : 'bad')}, h('i', {}, r.pass ? '✓' : '×'), h('div', {}, h('b', {}, r.pass ? 'Passed' : 'Did not pass'), h('small', {}, `on ${r.views_held_out} views it had never seen`)), h('span', {cls: 'tag tag-sim'}, 'sim')),
      h('div', {cls: 'gauges'}, gauge('In the picture', r.px, c.pass_px, 'px'), gauge('In the room', r.mm, c.pass_mm, 'mm')),
      h('p', {cls: 'quiet'}, `Against the hidden truth: camera ${r.camera_mm.toFixed(1)} mm and ${r.camera_deg.toFixed(2)}° off, marker ${r.marker_mm.toFixed(1)} mm off.`));
  }
  function foot(c) {
    return h('footer', {cls: 'drawer-foot'}, h('p', {}, `Sim only. The camera and marker are hidden somewhere new each session. Corners come from the simulated camera with ${c.noise_px} px of noise; no pictures are read.`),
      h('div', {}, h('button', {cls: 'link', onclick: act(() => post('/api/move-camera'))}, 'Move the camera'), h('button', {cls: 'link', onclick: act(() => post('/api/session'))}, 'New session')));
  }
  return {el, update};
}

// -- Deploy ------------------------------------------------------------------------------

function deployDrawer(L, close, wanted, stopButton) {
  const {el, body} = shell('Deploy a policy', 'Pick one, check the list, run it.', close);
  let list = null, id = wanted, tab = 'approved', target = L.mode, person = false, check = null, last = '', asked = 0;
  get('/api/policies').then(all => {
    // every FR3 policy that has a deploy block is listed; only "deployable" ones can run (the server refuses the rest)
    const num = x => x.id.split(/(\d+)/).map(t => /^\d+$/.test(t) ? t.padStart(6, '0') : t).join('');
    const rest = all.filter(p => p.status !== 'deployable' && p.robot === 'fr3' && p.deploy && p.deploy.targets)
      .sort((a, b) => num(a) < num(b) ? 1 : -1);
    list = [...all.filter(p => p.status === 'deployable'), ...rest];
    // "approved" on a card: it did its job on the real arm (2026-12-19). Everything else is a draft.
    const pick = list.find(p => p.id === ((L.state.policy || {}).id || id)) || inTab('approved')[0] || list[0];
    if (pick) { id = pick.id; tab = pick.approved ? 'approved' : 'drafts'; }
    ask();
  }).catch(e => toast(e.message));
  const inTab = t => list.filter(p => !!p.approved === (t === 'approved'));
  const show = t => { if (t === tab || !inTab(t).length) return; tab = t; id = inTab(t)[0].id; check = null; ask(); };
  async function ask() {
    if (!id) return update(true);
    const want = id + target;
    asked = Date.now();
    try {
      const c = await get(`/api/checklist?id=${encodeURIComponent(id)}&target=${target}&person=${person ? 1 : 0}`);
      if (want === id + target) check = c;
    } catch (e) { check = null; }
    update(true);
  }
  function update(fromAsk) {
    if (!list) return put(body, h('p', {cls: 'quiet'}, 'Loading…'));
    if (!fromAsk && Date.now() - asked > 900) return ask();
    const st = L.state, p = list.find(x => x.id === id);
    const run = st.policy;
    const key = JSON.stringify([id, tab, target, person, check, run && [run.id, Math.floor(run.seconds)], st.last_run, st.calibration.status]);
    if (key === last) return;
    last = key;
    if (!p) return put(body, h('div', {cls: 'empty'}, h('p', {}, 'Nothing is ready to run yet.')));
    const dep = p.deploy;
    put(body,
      h('div', {cls: 'seg wide', role: 'group', 'aria-label': 'Approved or drafts'}, [['approved', 'Approved'], ['drafts', 'Drafts']].map(([t, label]) =>
        h('button', {cls: tab === t ? 'on' : '', 'aria-pressed': String(tab === t), disabled: !!run, onclick: () => show(t)}, `${label} (${inTab(t).length})`)),
        h('button', {onclick: () => { close(); location.hash = '#longest'; }}, 'Longest bounce')),
      h('p', {cls: 'quiet'}, tab === 'approved' ? 'These have worked on the real arm.' : 'Older versions and experiments. Not proven on the real arm.'),
      h('label', {cls: 'field'}, h('span', {}, 'Policy'), h('select', {cls: 'large', disabled: !!run, onchange: ev => { id = ev.target.value; check = null; ask(); }}, [['Ready to run', x => x.status === 'deployable'], ['Locked: not cleared to run from here', x => x.status !== 'deployable']].map(([label, f]) => inTab(tab).some(f) ?
        h('optgroup', {label}, inTab(tab).filter(f).map(x => h('option', {value: x.id, selected: x.id === id}, x.name + (x.sample ? '  (sample)' : '')))) : null))),
      p.status !== 'deployable' ? h('p', {cls: 'flag warn'}, `Locked: this one is marked "${p.status}", so it cannot run from here yet.`) : null,
      h('p', {cls: 'one-line'}, p.one_line, p.sample ? h('span', {cls: 'tag tag-sample'}, 'sample') : null),
      h('div', {cls: 'mini-box'}, flowDiagram(p.flow, {mini: true})),
      h('div', {cls: 'seg wide'}, h('button', {cls: target === 'sim' ? 'on' : '', onclick: () => { target = 'sim'; ask(); }}, 'Sim'),
        h('button', {cls: target === 'real' ? 'on' + (p.deploy.targets.includes('real') ? '' : ' locked') : (p.deploy.targets.includes('real') ? '' : 'locked'), onclick: () => { target = 'real'; ask(); }}, p.deploy.targets.includes('real') ? null : lock(), 'Real robot')),
      target === 'real' && check && !check.allowed ? h('p', {cls: 'flag warn'}, 'Locked until every line below is ticked.') : null,
      target === 'real' && check && check.allowed ? h('p', {cls: 'flag'}, p.task === 'bounce' ? 'The arm goes home, rolls the ball to the middle, tosses it and bounces it until it drops or 2 minutes pass. Put the ball on the paddle first. Stop eases it back to level.'
        : 'The arm goes home, waits for you to drop the ball, then balances until it falls off or 2 minutes pass. Stop eases it back to level.') : null,
      h('ul', {cls: 'check-list big'}, (check ? check.rows : []).filter(r => r.needed || r.key === 'calibrated' || r.key === 'still').map(r => {
        const cls = !r.needed ? 'skip' : r.ok ? 'ok' : r.state === 'running' ? 'busy' : 'bad';
        if (r.key === 'person' && r.needed) return h('li', {cls}, h('label', {cls: 'tick'}, h('input', {type: 'checkbox', checked: person, onchange: ev => { person = ev.target.checked; ask(); }}), h('b', {}, r.text)));
        return h('li', {cls}, h('i', {cls: 'mark-i', 'aria-label': r.needed ? (r.ok ? 'yes' : 'no') : 'not needed'}), h('div', {}, h('b', {}, r.text), h('small', {}, !r.needed ? (r.why || 'Not needed for this one') : r.state === 'running' ? 'Checking…' : r.ok ? '' : r.why)));
      })),
      run ? h('div', {cls: 'running'}, h('div', {}, h('small', {}, `Running in ${run.target}, ${Math.floor(run.seconds)} s`), h('b', {}, run.name)), stopButton())
        : h('button', {cls: 'btn primary huge', disabled: !check || !check.allowed, onclick: async () => {
          try { await post('/api/deploy', {id, target, person}); await L.refresh(); } catch (e) { toast(e.message); ask(); }
        }}, target === 'real' ? [check && check.allowed ? null : lock(), 'Run on the robot'] : 'Run in the sim'),
      !run && st.last_run ? h('p', {cls: 'quiet'}, `Last: ${st.last_run.name}, ${st.last_run.seconds} s. ${st.last_run.why}.`) : null,
      h('p', {cls: 'quiet'}, `Limited to ${dep.max_joint_speed_deg_s}°/s and the joint limits. The sim runs the same limiter.`));
  }
  return {el, update: () => update(false)};
}
