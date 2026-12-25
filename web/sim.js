/* Controls and read-outs of the engine simulator. The physics, network and controllers are in engine.js. */
import { Engine, LIMIT, STEP } from './engine.js';
const $ = id => document.getElementById(id), SLOW = 8;
const base = { p: 10, throttle: 100, temp: 300, mr: 1.8 };
/* name, start, change, seconds the change takes */
const CASES = [
  ['Steady burn', base, {}, .3], ['More oxidiser', base, { mr: 2.5 }, .3], ['Pressure climbs', { p: 3.5, throttle: 70, temp: 300, mr: 2.7 }, { p: 15 }, .3],
  ['Throttle down', { p: 15, throttle: 100, temp: 355, mr: 2.25 }, { throttle: 40 }, .3], ['Colder propellant', { p: 15, throttle: 80, temp: 360, mr: 2.2 }, { temp: 280 }, .3],
  ['Mixture sweep', { p: 10, throttle: 100, temp: 300, mr: 1.7 }, { mr: 3.3 }, .8], ['Everything at once', { p: 3, throttle: 60, temp: 300, mr: 3 }, { p: 18, mr: 2.6 }, .3]];
const CTRL = [['off', 'Nobody'], ['rule', 'Simple rule'], ['trained', 'Trained controller']], VIEWS = ['Cut open', 'Closed', 'Across the chamber'];
const DIALS = { p: v => (+v).toFixed(1) + ' MPa', throttle: v => Math.round(v) + '%', temp: v => Math.round(v) + ' K', mr: v => (+v).toFixed(2) };
const radios = (name, list, on) => list.map((n, i) => `<label><input type="radio" name="${name}" id="${name}-${i}" value="${i}" ${i === on ? 'checked' : ''}><span>${n}</span></label>`).join('');

export function simulate(world) {
  $('cases').innerHTML = radios('case', CASES.map(c => c[0]), 1); $('ctrl').innerHTML = radios('ctrl', CTRL.map(c => c[1]), 0); $('views').innerHTML = radios('eng', VIEWS, 0);
  const css = getComputedStyle(document.documentElement), CALM = css.getPropertyValue('--calm').trim(), HOT = css.getPropertyValue('--hot').trim(), box = $('trace'), g = box.getContext('2d'), HIST = 150;
  let e, chosen = 1, ctrl = 'off', pending = null, seen = false, held = false, last = 0, owed = 0, log = [], broke = false, warned = false, said = '';
  const say = t => { if (t !== said) $('verdict').textContent = said = t; };

  function start() { const c = CASES[chosen]; e = new Engine(c[1], 1 + (Math.random() * 1e9 | 0)); e.control = ctrl; pending = { at: .15, to: c[2], d: c[3] }; log = []; broke = warned = false; hold(false); show(); }
  function hold(v) { held = v; world.set({ freeze: v }); $('hold').textContent = v ? 'Continue' : 'Pause'; }
  function tick() { if (pending && e.time >= pending.at) { e.move(pending.to, pending.d); pending = null; } e.step(); log.push([e.peak, e.prob]); if (log.length > HIST) log.shift(); if (e.peak > LIMIT) broke = true; if (e.prob >= .5) warned = true; }
  function show() {
    const a = e.peak || .002, hot = a > LIMIT, alarm = e.prob >= .5; world.set({ amp: a }); $('simulator').style.setProperty('--now', hot ? HOT : CALM);
    $('amp').textContent = $('amp2').textContent = (a * 100).toFixed(1) + '%'; $('warn').textContent = e.prob < .01 ? '<1%' : e.prob > .99 ? '>99%' : Math.round(e.prob * 100) + '%'; $('corr').textContent = (e.dmr > .004 ? '+' : e.dmr < -.004 ? '−' : '') + Math.abs(e.dmr).toFixed(2);
    for (const k in DIALS) { const s = $('s-' + k), v = chosen < 0 ? e.goal[k] : e.op[k]; s.value = v; $('o-' + k).textContent = DIALS[k](v); s.setAttribute('aria-valuetext', DIALS[k](v)); s.style.setProperty('--at', (v - s.min) / (s.max - s.min) * 100 + '%'); }
    say(hot ? ctrl === 'off' ? 'Unstable. Hand control to the rule or the trained controller.' : 'Unstable. The controller is pulling it back.' : alarm ? 'Warning. The network expects trouble within 100 ms.' : broke && ctrl !== 'off' ? 'Steady again. The controller changed the mixture to calm the flame.' : broke ? 'Steady again on its own.' : warned ? ctrl === 'off' ? 'Steady for now.' : 'Trouble came close, and the controller steadied it.' : ctrl !== 'off' && Math.abs(e.dmr) > .02 && !pending ? 'Steady. The controller is holding a small correction.' : 'Steady.');
    draw();
  }
  function draw() {
    const r = Math.min(2, devicePixelRatio || 1), w = box.clientWidth, h = box.clientHeight; if (!w) return; if (box.width !== Math.round(w * r) || box.height !== Math.round(h * r)) { box.width = Math.round(w * r); box.height = Math.round(h * r); }
    g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, w, h); const L = 8, B = h - 16, X = i => (i + HIST - log.length) / (HIST - 1) * w, Y = a => B - a / .13 * (B - L);
    g.fillStyle = '#3a1916'; log.forEach(([, p], i) => { if (p >= .5) g.fillRect(Math.floor(X(i)), L, Math.ceil(w / (HIST - 1)), B - L); });
    g.strokeStyle = '#8d98a2'; g.lineWidth = 1; g.setLineDash([5, 5]); g.beginPath(); g.moveTo(0, Y(LIMIT)); g.lineTo(w, Y(LIMIT)); g.stroke(); g.setLineDash([]);
    g.lineWidth = 2.5; g.lineJoin = 'round'; for (let i = 1; i < log.length; i++) { g.strokeStyle = log[i][0] > LIMIT ? HOT : CALM; g.beginPath(); g.moveTo(X(i - 1), Y(log[i - 1][0])); g.lineTo(X(i), Y(log[i][0])); g.stroke(); }
    g.fillStyle = '#b3bcc4'; g.font = '500 14px "Public Sans",sans-serif'; g.textBaseline = 'bottom'; g.fillText('5% limit', 0, Y(LIMIT) - 4); 
  }
  function loop(t) { requestAnimationFrame(loop); const dt = Math.min(.25, (t - last) / 1000); last = t; if (!seen || held || document.hidden) return; owed += dt / SLOW; if (owed < STEP) return; let n = 0; while (owed >= STEP && n++ < 3) { tick(); owed -= STEP; } if (owed > STEP) owed = 0; show(); }

  $('cases').addEventListener('change', x => { chosen = +x.target.value; start(); });
  $('ctrl').addEventListener('change', x => { ctrl = CTRL[+x.target.value][0]; e.control = ctrl; if (held) hold(false); show(); });
  $('views').addEventListener('change', x => { world.spin?.(null); world.set({ view: +x.target.value }); });
  $('hold').addEventListener('click', () => hold(!held)); $('again').addEventListener('click', () => { if (chosen < 0) { e = Object.assign(new Engine(e.goal, 1 + (Math.random() * 1e9 | 0)), { control: ctrl }); log = []; broke = warned = false; hold(false); show(); } else start(); });
  for (const k in DIALS) { const s = $('s-' + k); s.addEventListener('input', () => { const v = +s.value; if (pending) pending = null; if (chosen >= 0) { e.goal = { ...e.op }; chosen = -1; } e.move({ [k]: v }, .15); $('cases').querySelectorAll('input').forEach(i => { i.checked = false; }); if (held) hold(false); show(); }); }
  /* drag to turn the engine; vertical swipes still scroll the page */
  const st = $('stage'); let from = null; st.addEventListener('pointerdown', x => { from = [x.clientX, x.clientY]; st.setPointerCapture(x.pointerId); st.classList.add('held'); }); st.addEventListener('pointermove', x => { if (!from) return; world.spin?.((from[0] - x.clientX) * .008, x.pointerType === 'mouse' ? (x.clientY - from[1]) * .006 : 0); from = [x.clientX, x.clientY]; }); for (const n of ['pointerup', 'pointercancel']) st.addEventListener(n, () => { from = null; st.classList.remove('held'); });
  new IntersectionObserver(([x]) => { seen = x.isIntersecting; }, { rootMargin: '-15% 0px' }).observe($('simulator')); new ResizeObserver(draw).observe(box);
  start(); requestAnimationFrame(loop);
}
