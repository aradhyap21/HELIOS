/* Page behaviour. Figures come from the project's own plots, code and trained network. */
import { createWorld } from './scene.js';
import Lenis from './vendor/lenis-1.3.32.min.js';
const $ = id => document.getElementById(id), root = document.documentElement, still = matchMedia('(prefers-reduced-motion: reduce)').matches;
// hydrogen %, pressure swing (RMS, Pa), level of the 300 to 1000 Hz tone (dB), its frequency (Hz): Stanford recordings, 305 mm, equivalence ratio 0.5
const RUNS = [[45, 21.0, 119.6, 503], [50, 25.9, 121.9, 500], [60, 32.3, 123.8, 500], [65, 38.1, 125.1, 503], [70, 74.1, 131.2, 486], [72, 311.9, 143.8, 483], [73, 881.5, 152.9, 476], [75, 1092.4, 154.7, 474], [77, 1340.8, 156.5, 474], [80, 1706.6, 158.6, 474]].map(([h2, rms, nb, f0]) => ({ h2, rms, nb, f0 }));
const MAX = 1706.6, HALF = RUNS.filter(r => [50, 60, 65, 70, 72, 73, 80].includes(r.h2)), HEAT = [.05, .37, .43, .5, .7, .87, 1], num = v => Math.round(v).toLocaleString('en');

let world = { set() {}, ridges() {}, pause() {}, paused: true };
try { world = createWorld({ canvas: $('sky'), marks: $('marks'), runs: RUNS, wave: WAVE, still, off: () => document.documentElement.classList.add('nogl'), ready: () => document.documentElement.classList.remove('loading') }); } catch (e) { console.warn('3D is off:', e.message); root.classList.add('nogl'); document.documentElement.classList.remove('loading'); $('pause').hidden = true; }

/* smooth wheel scrolling on top of the native scroll position; touch and keys stay native */
if (!still) { const l = new Lenis({ lerp: .085, anchors: true, prevent: n => n.matches?.('pre,.scroll') }); const f = t => { l.raf(t); requestAnimationFrame(f); }; requestAnimationFrame(f); }

const tweens = new Map();
function roll(el, to, write) { const from = el._v ?? to; el._v = to; if (still || from === to) return void (el.textContent = write(to)); cancelAnimationFrame(tweens.get(el)); const t0 = performance.now(), f = t => { const u = Math.min(1, (t - t0) / 600), e = 1 - (1 - u) ** 3; el.textContent = write(from + (to - from) * e); if (u < 1) tweens.set(el, requestAnimationFrame(f)); }; f(t0); }

/* opening strip: two seconds of each recording, all to one square-root scale so the quiet ones stay readable */
const N = 64;
$('cells').innerHTML = HALF.map((r, i) => { const g = v => 36.5 * Math.sqrt(Math.max(0, v) / 2690), hot = r.nb > 140, [up, down] = STRIP[i]; return `<label style="--c:var(--${hot ? 'hot' : 'calm'})"><input type="radio" name="h2" id="h2-${r.h2}" value="${i}" ${i === 3 ? 'checked' : ''} aria-label="${r.h2}% hydrogen"><svg viewBox="0 0 ${N * 4} 74" preserveAspectRatio="none" aria-hidden="true">${up.map((a, x) => { const u = Math.max(.8, g(a)), d = Math.max(.8, g(down[x])); return `<rect x="${x * 4}" y="${(37 - u).toFixed(1)}" width="2.4" height="${(u + d).toFixed(1)}"/>`; }).join('')}</svg><span>${r.h2}%</span></label>`; }).join('');
function pick(i) { const r = HALF[i], hot = r.nb > 140; world.set({ heat: HEAT[i], swing: Math.log(r.rms / 20) / Math.log(MAX / 20) }); root.style.setProperty('--flame', `var(--${hot ? 'hot' : 'calm'})`); roll($('pa'), r.rms, v => num(v) + ' Pa'); $('state').textContent = `pressure swing at ${r.h2}% hydrogen, ${r.h2 === 72 ? 'bursting in and out of instability' : hot ? 'unstable' : 'stable'}`; }
$('cells').addEventListener('change', e => pick(+e.target.value));
const lab = () => { $('pause').textContent = world.paused ? 'Play motion' : 'Pause motion'; $('pause').setAttribute('aria-pressed', world.paused); };
$('pause').addEventListener('click', () => { world.pause(!world.paused); lab(); }); lab();

$('table').innerHTML = '<thead><tr><th>Hydrogen</th><th>Swing</th><th>Tone</th><th>Level</th></tr></thead><tbody>' + RUNS.map(r => `<tr><td>${r.h2}%</td><td>${num(r.rms)} Pa</td><td>${r.f0} Hz</td><td>${r.nb.toFixed(1)} dB</td></tr>`).join('') + '</tbody>';

/* threshold */
function cut() { const m = +$('thr').value, on = RUNS.filter(r => r.nb > m).length; world.set({ thr: m }); $('thr').style.setProperty('--at', (m - 115) / 50 * 100 + '%'); $('nlow').textContent = 10 - on; $('nhigh').textContent = on; $('thro').textContent = m + ' dB'; $('thr').setAttribute('aria-valuetext', `${m} decibels, ${10 - on} stable, ${on} unstable`);
  $('cutnote').textContent = m === 140 ? 'The project’s setting. Its split agrees with the stability map Stanford published.' : on === 5 ? 'Same labels as the project’s 140 dB.' : on === 0 || on === 10 ? 'Every recording has the same label, so there is nothing to learn.' : `${on} of these ten would count as unstable, not 5.`; }
$('thr').addEventListener('input', cut);

/* window length */
function win(n) { const s = (19 * (n - Math.floor(n / 2)) + n) / 40000; world.set({ half: s / 1.25 / 2 }); roll($('span'), s * 1000, v => Math.round(v) + ' ms'); $('heard').textContent = `of signal, telling apart tones ${Math.round(40000 / n)} Hz from each other. ${n === 257 ? 'The simulator uses these.' : 'Finer pitch, but slower to react.'}`; }
document.querySelectorAll('[name=win]').forEach(r => r.addEventListener('change', () => win(+r.value)));

/* the network */
const T = 20, F = 17, X = new Float32Array(T * F), FIVE = [2, 5, 6, 9, 12], PATS = [['noise', 'Only noise'], ['rise', 'Five bands rising'], ['fall', 'Five bands fading'], ['loud', 'Five bands loud']]; let pat = 'rise', rising = new Set(), seed = 5;
const rnd = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32, fill = (f, fn) => { for (let t = 0; t < T; t++) X[t * F + f] = fn(t / 19); };
$('pats').innerHTML = PATS.map(([v, n]) => `<label><input type="radio" name="pat" id="pat-${v}" value="${v}" ${v === pat ? 'checked' : ''}><span>${n}</span></label>`).join('');
$('bands').innerHTML = Array.from({ length: F }, (_, f) => `<label><input type="checkbox" id="band-${f + 3}" value="${f}" aria-label="${f + 3} to ${f + 4} kilohertz"><span>${f + 3}</span></label>`).join('');
function load(p) { pat = p; seed = 5; rising = new Set(p === 'rise' ? FIVE : []); for (let f = 0; f < F; f++) fill(f, rnd); if (p !== 'noise') FIVE.forEach(f => fill(f, p === 'rise' ? u => .25 + .8 * u : p === 'fall' ? u => 1.05 - .8 * u : () => .95)); score(); }
function score() { const p = TCN.predict(X), n = rising.size, hot = p >= .5; roll($('score'), p * 100, v => v < 1 ? '<1%' : v > 99 ? '>99%' : Math.round(v) + '%'); $('network').style.setProperty('--risk', `var(--${hot ? 'hot' : 'calm'})`); $('bands').querySelectorAll('input').forEach((b, f) => { b.checked = rising.has(f); });
  const count = `${n} ${n === 1 ? 'band is' : 'bands are'} rising`; $('why').textContent = 'chance of instability. ' + (hot ? `${count}. Anything from 50% raises the alarm.` : pat === 'fall' ? 'The same five bands are fading, so there is no alarm.' : pat === 'loud' ? 'Five bands are at full strength, but none is rising.' : n ? `${count}, not enough for an alarm.` : 'Random energy in every band, and nothing rises.'); world.ridges(X, rising); }
$('pats').addEventListener('change', e => load(e.target.value));
$('bands').addEventListener('change', e => { const f = +e.target.value; if (pat === 'fall' || pat === 'loud') { FIVE.forEach(b => fill(b, rnd)); } if (rising.has(f)) { rising.delete(f); fill(f, rnd); } else { rising.add(f); fill(f, u => .25 + .8 * u); } pat = ''; $('pats').querySelectorAll('input').forEach(r => { r.checked = false; }); score(); });

/* depth: n layers reach 1 + 4(2^n - 1) windows */
$('layers').innerHTML = [1, 2, 3, 4, 5].map(n => `<label><input type="radio" name="layers" id="layers-${n}" value="${n}" ${n === 3 ? 'checked' : ''}><span>${n} ${n === 1 ? 'layer' : 'layers'}</span></label>`).join('');
function depth(n) { const r = 1 + 4 * (2 ** n - 1); world.set({ layers: n }); $('reach').textContent = `${Math.min(20, r)} of 20`; $('reachnote').textContent = r < 20 ? `windows of history reached. The rest stay dark.` : `windows of history reached. ${n === 3 ? 'Three' : n === 4 ? 'Four' : 'Five'} layers could cover ${r}.`; }
$('layers').addEventListener('change', e => depth(+e.target.value));

/* the loop, from each part's README */
const MODS = [['simulator', 1, 'Makes chamber pressure from eight sound waves and a flame that answers late. Its growth rates match a direct solution of the same equations.', 'Chamber pressure, throttle, propellant temperature and mixture ratio', 'A pressure signal in bar at 80 kHz'],
  ['stft', 1, 'Turns pressure into the energy of 17 frequency bands, from live buffers or whole recordings.', 'A pressure signal at 40 kHz or more', '17 band energies per window, with times and labels'],
  ['tcn', 1, 'The network. On unseen simulated engines it warned of 83% of instabilities while the engine was still steady, with 1.6% false alarms.', '20 windows of 17 band energies', 'A chance of instability from 0 to 1'],
  ['rl', 1, 'A trained controller behind a hard safety limit. In 400 simulated upsets it stopped 99.4% of instabilities. A simple rule stopped 98.7%.', 'Chance of instability, confidence and engine state', 'A mixture change within 0.5 and an injector phase change within 10°'],
  ['integration', 1, 'Runs the whole loop and logs every hand-off. Sensing, warning and answering took 3 ms of the 100 ms available.', 'The controller’s action', 'New engine settings and the time they were applied']];
$('mods').innerHTML = MODS.map((m, i) => `<label><input type="radio" name="mod" id="mod-${m[0]}" value="${i}" ${i === 2 ? 'checked' : ''}><span>${m[0]}</span></label>`).join('');
function part(i) { const m = MODS[i]; world.set({ mod: i }); $('panel').innerHTML = `<div><h3>What ${m[0]} does</h3><p>${m[2]}</p></div><div><h3>Takes in</h3><p>${m[3]}</p></div><div><h3>Hands on</h3><p>${m[4]}</p></div>`; }
$('mods').addEventListener('change', e => part(+e.target.value));

$('copy').addEventListener('click', async () => { let ok = true; try { await navigator.clipboard.writeText($('cmd').textContent); } catch { ok = false; getSelection().selectAllChildren($('cmd')); } $('copy').textContent = ok ? 'Commands copied' : 'Selected, now copy'; setTimeout(() => { $('copy').textContent = 'Copy the commands'; }, 2200); });

pick(3); cut(); win(2047); load('rise'); depth(3); part(2);
