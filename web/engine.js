/* The HELIOS closed loop in the browser: simulator/model.py, stft/streaming.py, tcn/model.py,
   rl/safety.py and the trained PPO policy, ported line by line. No canned results. */
import M from './models.js';

function unpack({ shapes, data }) {
  const raw = Uint8Array.from(atob(data), c => c.charCodeAt(0)), v = new DataView(raw.buffer), out = {}; let at = 0;
  const half = h => { const s = h & 0x8000 ? -1 : 1, e = h >> 10 & 31, f = h & 1023; return e ? s * 2 ** (e - 15) * (1 + f / 1024) : s * 2 ** -24 * f; };
  for (const [name, shape] of shapes) { const n = shape.reduce((a, b) => a * b, 1), a = new Float32Array(n); for (let i = 0; i < n; i++, at += 2) a[i] = half(v.getUint16(at, true)); out[name] = { a, shape }; }
  return out;
}
const NET = unpack(M.net), POL = unpack(M.policy), T = 20, F = 17;

/* simulator/config.py and model.py */
const ZERO = [1.8412, 3.0542, 3.8317, 4.2012, 5.3176, 5.3314, 6.4156, 6.7061], NM = 8, RATE = 80000, DT = .01, N = 800;
export const MODES = ZERO, LIMIT = .05, STEP = DT;
const OMEGA = ZERO.map(z => z * 1200 / .09), SAT = 3000, FORCE = 2e-5, NOISE = 3e-4, clamp = (x, a, b) => Math.max(a, Math.min(b, x));
export function growth(o) {
  const lag = .255e-3 * (o.p / 10) ** -.08 * (o.temp / 300) ** -.4 * (o.throttle / 100) ** -.08 * (1 + .12 * (o.mr - 2.6)), g0 = 115 * Math.exp(-(((o.mr - 2.6) / .8) ** 2)) * (o.p / 10) ** .1;
  return ZERO.map((z, i) => { const r = z / ZERO[0], g = g0 * Math.sqrt(r), ph = OMEGA[i] * lag - (o.phase || 0) * Math.PI / 180; return [-80 * r + g * Math.cos(ph), -g * Math.sin(ph)]; });
}

/* 257-point spectra, kept to the 3-20 kHz bins that are used */
const WIN = 257, HOP = 129, BUF = 2 * 21 * HOP + 40, K0 = Math.ceil(3000 / (40000 / WIN)), K1 = Math.ceil(20000 / (40000 / WIN)) - 1, COS = [], SIN = [], BAND = [];
{ const h = Array.from({ length: WIN }, (_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / WIN)), sum = h.reduce((a, b) => a + b); for (let k = K0; k <= K1; k++) { COS.push(Float32Array.from(h, (w, i) => w / sum * Math.cos(2 * Math.PI * k * i / WIN))); SIN.push(Float32Array.from(h, (w, i) => w / sum * Math.sin(2 * Math.PI * k * i / WIN))); BAND.push(Math.floor((k * 40000 / WIN - 3000) / 1000)); } }
export function features(buf) {
  const L = M.taps.length, x = new Float32Array((buf.length - L + 1) / 2 | 0), out = new Float32Array(T * F);
  for (let i = 0; i < x.length; i++) { let s = 0; for (let j = 0; j < L; j++) s += M.taps[j] * buf[2 * i + j]; x[i] = s; }
  for (let t = 0; t < T; t++) { const o = 1 + t * HOP, pw = new Float64Array(F), n = new Uint8Array(F);
    for (let k = 0; k < COS.length; k++) { let a = 0, b = 0; const c = COS[k], s = SIN[k]; for (let i = 0; i < WIN; i++) { a += x[o + i] * c[i]; b += x[o + i] * s[i]; } pw[BAND[k]] += a * a + b * b; n[BAND[k]]++; }
    for (let f = 0; f < F; f++) out[t * F + f] = 10 * Math.log10(pw[f] / n[f] + 1e-12); }
  return out;
}

/* tcn/model.py */
function conv(x, name, dil) {
  const { a: w, shape: [O, I, K] } = NET[name + '.weight'], b = NET[name + '.bias'].a, y = new Float32Array(O * T);
  for (let o = 0; o < O; o++) { y.fill(b[o], o * T, o * T + T); for (let i = 0; i < I; i++) for (let k = 0; k < K; k++) { const q = w[(o * I + i) * K + k], d = (K - 1 - k) * dil; for (let t = d; t < T; t++) y[o * T + t] += q * x[i * T + t - d]; } }
  return y;
}
export function predict(feat) {
  let x = new Float32Array(F * T); for (let t = 0; t < T; t++) for (let f = 0; f < F; f++) x[f * T + t] = (feat[t * F + f] - M.mean[f]) / M.std[f];
  for (let l = 0; l < 5; l++) { const n = 'network.' + l, d = 2 ** l, h = conv(x, n + '.conv1', d); for (let i = 0; i < h.length; i++) if (h[i] < 0) h[i] = 0; const y = conv(h, n + '.conv2', d), g = conv(y, n + '.gate_conv', 1), r = l ? x : conv(x, n + '.downsample', 1); x = y.map((v, i) => Math.max(0, Math.tanh(v) / (1 + Math.exp(-g[i])) + r[i])); }
  let z = NET['fc.bias'].a[0]; for (let c = 0; c < 32; c++) { let m = 0; for (let t = 0; t < T; t++) m += x[c * T + t]; z += NET['fc.weight'].a[c] * m / T; }
  return 1 / (1 + Math.exp(-(M.scale * z + M.bias)));
}

/* controllers: observation -> wanted [mixture change, injector phase] */
const dense = (x, n) => { const { a, shape: [O, I] } = POL[n + '.w'], b = POL[n + '.b'].a; return Array.from({ length: O }, (_, o) => { let s = b[o]; for (let i = 0; i < I; i++) s += a[o * I + i] * x[i]; return s; }); };
const sure = p => p <= 0 || p >= 1 ? 1 : 1 + p * Math.log2(p) + (1 - p) * Math.log2(1 - p);
export const CONTROL = {
  off: () => [0, 0],
  rule: o => o.prob < .5 ? [o.dmr, 0] : [o.mr > 2.6 ? .5 : -.5, 0],
  trained: o => { const x = [2 * o.prob - 1, 2 * sure(o.prob) - 1, (o.p * 10 - 105) / 95, (o.throttle - 55) / 45, o.mr - 2.5, o.dmr / .5, o.dph / 10], y = dense(dense(dense(x, 'a').map(Math.tanh), 'b').map(Math.tanh), 'o'); return [clamp(y[0], -1, 1) * .5, clamp(y[1], -1, 1) * 10]; }
};

const RANGE = { p: 15, throttle: 60, temp: 80, mr: 1.8 };
export class Engine {
  constructor(op, seed = 1) { this.seed = seed >>> 0 || 1; this.op = { ...op }; this.goal = { ...op }; this.ramp = null; this.dmr = this.dph = 0; this.time = 0; this.control = 'off'; const s = Math.sqrt(FORCE / 50); this.re = new Float64Array(NM); this.im = new Float64Array(NM); for (let i = 0; i < NM; i++) this.kick(i, s); this.ph = new Float64Array(NM); this.buf = new Float32Array(0); this.applied = { ...op, phase: 0 }; const all = []; let got = 0; while (got < BUF) { all.push(this.advance(this.applied)); got += N; } const j = new Float32Array(got); all.forEach((a, i) => j.set(a, i * N)); this.buf = j.slice(got - BUF); this.sense(); }
  rnd() { let t = this.seed = (this.seed + 0x6D2B79F5) >>> 0; t = Math.imul(t ^ t >>> 15, t | 1); t ^= t + Math.imul(t ^ t >>> 7, t | 61); return ((t ^ t >>> 14) >>> 0) / 4294967296; }
  gauss() { if (this.spare !== undefined) { const v = this.spare; this.spare = undefined; return v; } const r = Math.sqrt(-2 * Math.log(1 - this.rnd())), a = 2 * Math.PI * this.rnd(); this.spare = r * Math.sin(a); return r * Math.cos(a); }
  kick(i, s) { this.re[i] += s * this.gauss() / Math.SQRT2; this.im[i] += s * this.gauss() / Math.SQRT2; }
  advance(op) {
    const g0 = growth(this.applied), g1 = growth(op), S = 20, dt = DT / S, per = N / S, out = new Float32Array(N), s = Math.sqrt(2 * FORCE * dt), { re, im } = this; this.peak = 0;
    for (let k = 0; k < S; k++) { let P = 0; const r0 = re.slice(), i0 = im.slice(); for (let i = 0; i < NM; i++) P += re[i] ** 2 + im[i] ** 2;
      for (let i = 0; i < NM; i++) { const u = (k + .5) / S, own = r0[i] ** 2 + i0[i] ** 2, gr = g0[i][0] + (g1[i][0] - g0[i][0]) * u - SAT * (2 * P - own), gi = g0[i][1] + (g1[i][1] - g0[i][1]) * u, e = Math.exp(gr * dt), c = Math.cos(gi * dt) * e, q = Math.sin(gi * dt) * e; re[i] = r0[i] * c - i0[i] * q; im[i] = r0[i] * q + i0[i] * c; this.kick(i, s); }
      let A = 0; for (let i = 0; i < NM; i++) { A += re[i] ** 2 + im[i] ** 2; const w = OMEGA[i] / RATE, cw = Math.cos(w), sw = Math.sin(w); let c = Math.cos(this.ph[i]), q = Math.sin(this.ph[i]); for (let n = 0; n < per; n++) { const u = n / per; out[k * per + n] += (r0[i] + (re[i] - r0[i]) * u) * c - (i0[i] + (im[i] - i0[i]) * u) * q; const t = c * cw - q * sw; q = q * cw + c * sw; c = t; } this.ph[i] = (this.ph[i] + w * per) % (2 * Math.PI); }
      this.peak = Math.max(this.peak, Math.sqrt(A)); }
    for (let n = 0; n < N; n++) out[n] += NOISE * this.gauss(); this.applied = { ...op }; return out;
  }
  sense() { this.feat = features(this.buf); this.prob = predict(this.feat); }
  /* move the operating point over `seconds`, like the transients the controller was trained on */
  move(to, seconds = .3) { this.ramp = { from: { ...this.op }, to: { ...this.goal, ...to }, t: 0, d: seconds }; this.goal = this.ramp.to; }
  step() {
    const o = { prob: this.prob, ...this.op, dmr: this.dmr, dph: this.dph }, want = CONTROL[this.control](o);
    if (this.ramp) { const r = this.ramp; r.t += DT; const u = Math.min(1, r.t / r.d); for (const k in RANGE) this.op[k] = r.from[k] + (r.to[k] - r.from[k]) * u; if (u === 1) this.ramp = null; }
    /* rl/safety.py */
    let m = clamp(clamp(want[0], -.5, .5), this.dmr - .05, this.dmr + .05); m = clamp(m, 1.5 - this.op.mr, 3.5 - this.op.mr); this.dmr = m; this.dph = clamp(clamp(want[1], -10, 10), this.dph - 2, this.dph + 2);
    const x = this.advance({ ...this.op, mr: clamp(this.op.mr + this.dmr, 1.5, 3.5), phase: this.dph }), b = this.buf; b.copyWithin(0, N); b.set(x, b.length - N); this.time += DT; this.sense();
  }
}
