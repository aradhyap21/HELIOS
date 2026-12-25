// The forward pass of tcn/model.py (eval mode) plus Platt scaling, in plain JavaScript.
import { TCN_META, TCN_WEIGHTS_F16 } from './weights.js';
export const TCN = (() => {
  const bytes = Uint8Array.from(atob(TCN_WEIGHTS_F16), c => c.charCodeAt(0));
  const view = new DataView(bytes.buffer), W = {};
  const half = h => { const s = h & 0x8000 ? -1 : 1, e = h >> 10 & 31, f = h & 1023; return e ? s * 2 ** (e - 15) * (1 + f / 1024) : s * 2 ** -14 * (f / 1024); };
  let at = 0;
  for (const [name, shape] of TCN_META.shapes) {
    const n = shape.reduce((a, b) => a * b, 1), a = new Float32Array(n);
    for (let i = 0; i < n; i++, at += 2) a[i] = half(view.getUint16(at, true));
    W[name] = { a, shape };
  }
  // x is channels x time, row-major. Causal: only looks back.
  function conv(x, T, name, dil) {
    const { a: w, shape: [O, I, K] } = W[name + '.weight'], b = W[name + '.bias'].a, y = new Float32Array(O * T);
    for (let o = 0; o < O; o++) for (let t = 0; t < T; t++) {
      let s = b[o];
      for (let k = 0; k < K; k++) { const p = t - (K - 1 - k) * dil; if (p >= 0) for (let i = 0; i < I; i++) s += w[(o * I + i) * K + k] * x[i * T + p]; }
      y[o * T + t] = s;
    }
    return y;
  }
  // input: 20 windows x 17 bands, row-major
  function predict(input) {
    const T = 20, F = 17; let x = new Float32Array(F * T);
    for (let t = 0; t < T; t++) for (let f = 0; f < F; f++) x[f * T + t] = input[t * F + f];
    for (let l = 0; l < 5; l++) {
      const n = 'network.' + l, d = 2 ** l, h = conv(x, T, n + '.conv1', d).map(v => Math.max(0, v));
      const y = conv(h, T, n + '.conv2', d), g = conv(y, T, n + '.gate_conv', 1);
      const r = l ? x : conv(x, T, n + '.downsample', 1);
      x = y.map((v, i) => Math.max(0, Math.tanh(v) / (1 + Math.exp(-g[i])) + r[i]));
    }
    let z = W['fc.bias'].a[0];
    for (let c = 0; c < 32; c++) { let m = 0; for (let t = 0; t < T; t++) m += x[c * T + t]; z += W['fc.weight'].a[c] * m / T; }
    return 1 / (1 + Math.exp(-(TCN_META.scale * z + TCN_META.bias)));
  }
  return { predict };
})();
