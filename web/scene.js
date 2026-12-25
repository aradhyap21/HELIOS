/* One three.js world behind the page. Every section has a .view box; the subject flies from box to box
   and changes form: star, constellation, sorted line, ringed star, ridgelines, tunnel, orbit, horizon. */
import * as T from './vendor/three-0.187.min.js';

const NOISE = `
vec3 h3(vec3 p){p=fract(p*vec3(.1031,.1030,.0973));p+=dot(p,p.yxz+33.33);return fract((p.xxy+p.yxx)*p.zyx)*2.-1.;}
float n3(vec3 p){vec3 i=floor(p),f=p-i,u=f*f*f*(f*(f*6.-15.)+10.);
 return mix(mix(mix(dot(h3(i),f),dot(h3(i+vec3(1,0,0)),f-vec3(1,0,0)),u.x),mix(dot(h3(i+vec3(0,1,0)),f-vec3(0,1,0)),dot(h3(i+vec3(1,1,0)),f-vec3(1,1,0)),u.x),u.y),
 mix(mix(dot(h3(i+vec3(0,0,1)),f-vec3(0,0,1)),dot(h3(i+vec3(1,0,1)),f-vec3(1,0,1)),u.x),mix(dot(h3(i+vec3(0,1,1)),f-vec3(0,1,1)),dot(h3(i+vec3(1,1,1)),f-vec3(1,1,1)),u.x),u.y),u.z);}
float fbm(vec3 p){float s=0.,a=.5;for(int i=0;i<4;i++){s+=a*n3(p);p=p*2.03+7.1;a*=.5;}return s;}`;
const CALM = new T.Color('#7fdcff'), HOT = new T.Color('#ff6a55'), INK = new T.Color('#f1f4f6'), DIM = new T.Color('#5d6872'), BG = new T.Color('#050608');
const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v)), mix = (a, b, t) => a + (b - a) * t, smooth = t => t * t * (3 - 2 * t);
let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;

export function createWorld({ canvas, marks, runs, wave, still, chamber, off, ready }) {
  const gl = new T.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  gl.setClearColor(BG); gl.localClippingEnabled = true;
  const scene = new T.Scene(), cam = new T.PerspectiveCamera(32, 1, .05, 400), tan = Math.tan(16 * Math.PI / 180);
  const uni = { t: { value: 0 }, heat: { value: 0 }, swing: { value: 0 }, px: { value: 1 } };
  const add = (geo, mat, to = scene, K = T.Mesh) => { const m = new K(geo, mat); m.frustumCulled = false; to.add(m); return m; };
  const attr = (g, n, a, s) => g.setAttribute(n, new T.BufferAttribute(a, s));

  /* far stars, drawn with their own camera so they move more slowly than the page */
  const far = new T.Scene(), farCam = new T.PerspectiveCamera(50, 1, 1, 300);
  { const N = 2600, p = new Float32Array(N * 3), c = new Float32Array(N * 3), s = new Float32Array(N), v = new T.Vector3(), k = new T.Color();
    for (let i = 0; i < N; i++) { v.set(rnd() * 2 - 1, (rnd() * 2 - 1), rnd() * 2 - 1); if (rnd() < .45) v.y = v.y * .18 + v.x * .25; v.normalize().multiplyScalar(100); v.toArray(p, i * 3); s[i] = 1 + 2.6 * rnd() ** 7; k.copy(INK).lerp(rnd() < .5 ? CALM : HOT, rnd() * .5).multiplyScalar(.25 + .75 * rnd() ** 2); k.toArray(c, i * 3); }
    const g = new T.BufferGeometry(); attr(g, 'position', p, 3); attr(g, 'color', c, 3); attr(g, 'size', s, 1);
    far.add(new T.Points(g, new T.ShaderMaterial({ uniforms: uni, transparent: true, depthWrite: false, blending: T.AdditiveBlending,
      vertexShader: 'attribute float size;attribute vec3 color;varying vec3 c;uniform float px;void main(){c=color;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);gl_PointSize=size*px;}',
      fragmentShader: 'varying vec3 c;void main(){float d=length(gl_PointCoord-.5);gl_FragColor=vec4(c,smoothstep(.5,.2,d));}' }))); }

  /* the star */
  const star = new T.Group(); scene.add(star);
  const body = add(new T.SphereGeometry(1, 160, 110), new T.ShaderMaterial({ uniforms: uni,
    vertexShader: NOISE + `uniform float t,swing;varying vec3 p;varying vec3 n;varying vec3 e;
     float mode(vec3 a,float k){return cos(k*acos(clamp(dot(p,a),-1.,1.)));}
     void main(){p=normalize(position);
      float d=mode(normalize(vec3(.3,1.,.2)),9.)*sin(t*7.3)+.8*mode(normalize(vec3(1.,.1,-.5)),7.)*sin(t*5.1+1.)+.7*mode(normalize(vec3(-.4,.5,1.)),12.)*sin(t*9.7+2.);
      vec3 q=p*(1.+swing*.034*d);n=normalize(normalMatrix*p);vec4 m=modelViewMatrix*vec4(q,1.);e=-normalize(m.xyz);gl_Position=projectionMatrix*m;}`,
    fragmentShader: NOISE + `uniform float t,heat,swing;varying vec3 p;varying vec3 n;varying vec3 e;
     vec3 ramp(vec3 a,vec3 b,vec3 c,vec3 d,float v){return v<.4?mix(a,b,v/.4):v<.75?mix(b,c,(v-.4)/.35):mix(c,d,min(1.,(v-.75)/.35));}
     void main(){float s=t*.05;vec3 w=vec3(fbm(p*2.3+s),fbm(p*2.3+11.-s),fbm(p*2.3+23.));
      float fil=1.-abs(n3(p*4.2+w*3.2+s))*2.4,fine=1.-abs(n3(p*13.+w*5.-s*2.))*2.2,grain=fbm(p*24.+w*2.+s*4.);
      float v=clamp(.5*fil*fil+.24*fine+.55*grain+.07,0.,1.2);
      vec3 q=p+w*.55;float patches=(.42-abs(n3(q*2.1+3.+s*.6))*1.9)*.85+n3(q*5.5+w)*.55+n3(p*14.+w*3.)*.22,m=smoothstep(-.16,.2,patches+heat*1.7-1.12);
      vec3 cool=ramp(vec3(.004,.035,.07),vec3(.02,.26,.46),vec3(.28,.78,1.),vec3(.93,.99,1.),v);
      vec3 warm=ramp(vec3(.09,.004,.006),vec3(.72,.07,.035),vec3(1.,.38,.2),vec3(1.,.9,.74),v);
      float mu=clamp(dot(n,e),0.,1.);vec3 c=mix(cool,warm,m);c+=mix(vec3(.5,.9,1.),vec3(1.,.55,.3),m)*.35*(1.-abs(m*2.-1.))*fine;
      c*=.16+1.02*pow(mu,.8);c+=mix(vec3(.1,.42,.6),vec3(.72,.14,.07),m)*pow(1.-mu,2.6)*1.2;
      gl_FragColor=vec4(c,1.);}` }), star);
  const corona = add(new T.PlaneGeometry(6, 6), new T.ShaderMaterial({ uniforms: uni, transparent: true, depthWrite: false, blending: T.AdditiveBlending,
    vertexShader: 'varying vec2 q;void main(){q=position.xy;vec4 m=modelViewMatrix*vec4(0.,0.,0.,1.);float s=length(modelMatrix[0].xyz);m.xy+=position.xy*s;gl_Position=projectionMatrix*m;}',
    fragmentShader: NOISE + `uniform float t,heat,swing;varying vec2 q;void main(){float r=length(q);vec2 a=q/r;
     float ray=.55+.75*n3(vec3(a*3.1,t*.06))+.5*n3(vec3(a*9.,t*.1+r*.4));float i=exp(-max(r-1.,0.)*(4.6-swing*1.9))*ray*smoothstep(3.,1.6,r)*.42;
     float m=smoothstep(-.4,.4,n3(vec3(a*1.3,2.))+heat*1.7-.8);gl_FragColor=vec4(mix(vec3(.16,.6,.9),vec3(1.,.24,.12),m)*max(i,0.),1.);}` }), star);
  { const N = 2200, p = new Float32Array(N * 3), s = new Float32Array(N), v = new T.Vector3();
    for (let i = 0; i < N; i++) { v.set(rnd() - .5, rnd() - .5, rnd() - .5).normalize().toArray(p, i * 3); s[i] = rnd(); }
    const g = new T.BufferGeometry(); attr(g, 'position', p, 3); attr(g, 's', s, 1);
    add(g, new T.ShaderMaterial({ uniforms: uni, transparent: true, depthWrite: false, blending: T.AdditiveBlending,
      vertexShader: 'attribute float s;uniform float t,swing,px;varying float a;void main(){float l=fract(s*17.+t*(.05+.1*s));vec3 p=position*(1.+l*l*(.16+swing*.95));a=(1.-l)*min(1.,l*8.);gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);gl_PointSize=px*(1.1+1.5*s);}',
      fragmentShader: 'uniform float heat;varying float a;void main(){if(length(gl_PointCoord-.5)>.5)discard;gl_FragColor=vec4(mix(vec3(.5,.86,1.),vec3(1.,.5,.36),heat),a*.75);}' }), star, T.Points); }

  /* the engine */
  const engine = chamber?.({ gl, noise: NOISE, uni }); if (engine) scene.add(engine.root); gl.autoClear = false;

  /* ten recordings: constellation, then sorted by the energy that decides the label */
  const ten = new T.Group(); scene.add(ten);
  const X = h => (h - 62.5) / 35 * 6.2, Y = r => r / 1706.6 * 2.9 - 1.45;
  const chart = runs.map(r => new T.Vector3(X(r.h2), Y(r.rms), 0)), row = []; let dots, S_line;
  { const by = runs.map((r, i) => [r.nb, i]).sort((a, b) => a[0] - b[0]);
    S_line = (box, D) => { const u = 2 * (box.w - 15) / 6.4, d = D / u, taken = []; by.forEach(([nb, i]) => { const x = (nb - 115) / 50 * 6.4 - 3.2; let k = 0, y; for (;; k++) { y = (k % 2 ? 1 : -1) * Math.ceil(k / 2) * d; if (taken.every(q => Math.hypot(q[0] - x, q[1] - y) > d * .97)) break; } taken.push([x, y]); row[i] = new T.Vector3(x, y, 0); }); };
    const g = new T.BufferGeometry(); attr(g, 'position', new Float32Array(30), 3); attr(g, 'color', new Float32Array(30), 3); attr(g, 's', Float32Array.from(runs, () => rnd()), 1);
    dots = add(g, new T.ShaderMaterial({ uniforms: { ...uni, show: { value: 0 }, sz: { value: 60 } }, transparent: true, depthWrite: false, blending: T.AdditiveBlending,
      vertexShader: 'attribute vec3 color;attribute float s;uniform float sz,show;varying vec3 c;varying float k;void main(){c=color;k=s;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);gl_PointSize=sz*show;}',
      fragmentShader: NOISE + 'uniform float t,show;varying vec3 c;varying float k;void main(){vec2 q=(gl_PointCoord-.5)*2.;float r=length(q),core=smoothstep(.36,.32,r);float g=n3(vec3(q*9.,k*40.+t*.3));vec3 o=mix(c,vec3(1.),.35+.5*g)*core*(.75+.3*sqrt(max(0.,1.-r*r*8.)));o+=c*exp(-r*5.2)*.7*smoothstep(1.,.5,r);gl_FragColor=vec4(o*show,1.);}' }), ten, T.Points); }
  const thin = (n, color, K = T.Line) => { const g = new T.BufferGeometry(); attr(g, 'position', new Float32Array(n * 3), 3); return add(g, new T.LineBasicMaterial({ color, transparent: true, depthWrite: false }), ten, K); };
  const five = runs.map((r, i) => i), lineA = thin(five.length, '#9fb0bc');
  const wall = add(new T.PlaneGeometry(1, 1), new T.MeshBasicMaterial({ color: INK, transparent: true, depthWrite: false }), ten);

  /* 1.25 s of measured pressure as a ring */
  const ring = new T.Group(); ring.rotation.set(-1.22, .22, 0); scene.add(ring); let ringMat;
  { const n = wave.hi.length, sub = 2, p = new Float32Array(n * sub * 6), a = new Float32Array(n * sub * 2);
    for (let i = 0; i < n * sub; i++) { const f = i / (n * sub), th = f * Math.PI * 2 * .985, j = i / sub | 0; for (let e = 0; e < 2; e++) { const v = (e ? wave.hi[j] : wave.lo[j]) + 6, r = 2.05 + v * .0066, o = i * 6 + e * 3; p[o] = Math.cos(th) * r; p[o + 1] = Math.sin(th) * r; a[i * 2 + e] = f; } }
    const g = new T.BufferGeometry(); attr(g, 'position', p, 3); attr(g, 'a', a, 1);
    ringMat = new T.ShaderMaterial({ uniforms: { ...uni, at: { value: .3 }, half: { value: .2 }, show: { value: 0 }, gain: { value: 1 } }, transparent: true, depthWrite: false, blending: T.AdditiveBlending,
      vertexShader: 'attribute float a;varying float f;void main(){f=a;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
      fragmentShader: 'uniform float at,half_,show,gain;varying float f;void main(){float on=1.-smoothstep(0.,.003,abs(f-at)-half_);gl_FragColor=vec4(mix(vec3(.1,.16,.2),vec3(.62,.72,.76),on)*show*gain,1.);}'.replaceAll('half_', 'halfw') });
    ringMat.uniforms.halfw = ringMat.uniforms.half; add(g, ringMat, ring, T.LineSegments); }

  /* 17 bands by 20 windows as ridgelines */
  const ridges = new T.Group(); scene.add(ridges); const M = 96, land = [], goal = new Float32Array(340), now = new Float32Array(340), tint = new Float32Array(17), tintGoal = new Float32Array(17);
  for (let f = 0; f < 17; f++) {
    const idx = []; for (let i = 0; i < M - 1; i++) idx.push(i * 2, i * 2 + 1, i * 2 + 2, i * 2 + 1, i * 2 + 3, i * 2 + 2);
    const mk = (mat, dz) => { const g = new T.BufferGeometry(); attr(g, 'position', new Float32Array(M * 6), 3); g.setIndex(idx); const m = add(g, mat, ridges); m.position.z = (8 - f) * .27 + dz; return m; };
    land.push({ fill: mk(new T.MeshBasicMaterial({ color: BG, side: T.DoubleSide }), 0), edge: mk(new T.MeshBasicMaterial({ side: T.DoubleSide }), .004) });
  }
  function drawRidges() {
    for (let f = 0; f < 17; f++) { const a = land[f].fill.geometry.attributes.position, b = land[f].edge.geometry.attributes.position;
      for (let i = 0; i < M; i++) { const u = i / (M - 1) * 19, k = Math.min(18, u | 0), s = smooth(u - k), v = mix(now[k * 17 + f], now[(k + 1) * 17 + f], s), x = i / (M - 1) * 5.2 - 2.6, y = clamp(v, 0, 1.2) * .82; a.setXYZ(i * 2, x, y, 0); a.setXYZ(i * 2 + 1, x, -.12, 0); b.setXYZ(i * 2, x, y + .013 + tint[f] * .012, 0); b.setXYZ(i * 2 + 1, x, y - .008, 0); }
      a.needsUpdate = b.needsUpdate = true; land[f].edge.material.color.copy(DIM).lerp(INK, .55).lerp(HOT, tint[f]); }
  }

  /* 20 windows of the past as hoops */
  const tunnel = new T.Group(); scene.add(tunnel); const hoops = [], hoopGeo = new T.TorusGeometry(1, .011, 8, 120);
  for (let i = 0; i < 20; i++) { const m = add(hoopGeo, new T.MeshBasicMaterial({ color: DIM }), tunnel); m.position.set(Math.sin(i * .2) * .034 * i, i * i * .0016, -i * .72); hoops.push({ m, on: 1 }); }

  /* the closed loop */
  const orbit = new T.Group(); scene.add(orbit); orbit.add(new T.PointLight('#fff1e8', 9, 0, 1.4), new T.AmbientLight('#8fb8d0', .5)); const planets = [];
  const at = (k, r = 2.1) => new T.Vector3(Math.cos(Math.PI * (.75 - k * .5)) * r * 1.35, 0, -Math.sin(Math.PI * (.75 - k * .5)) * r);
  { const g = new T.SphereGeometry(.34, 48, 32);
    for (let k = 0; k < 4; k++) { const built = true, m = built ? add(g, new T.MeshStandardMaterial({ color: '#a8def2', roughness: .85, emissive: '#0c3a4c' }), orbit) : add(new T.WireframeGeometry(new T.IcosahedronGeometry(.34, 2)), new T.LineBasicMaterial({ color: '#7f8b95', transparent: true, opacity: .75 }), orbit, T.LineSegments); m.position.copy(at(k)); planets.push(m); } }
  const arcs = [0, 1, 2, 3].map(k => { const p = new Float32Array(61 * 3); for (let i = 0; i <= 60; i++) at(k + .16 + .68 * i / 60).toArray(p, i * 3); const g = new T.BufferGeometry(); attr(g, 'position', p, 3); const m = add(g, new T.LineBasicMaterial({ color: CALM }), orbit, T.Line); m.computeLineDistances(); return m; });
  const pulse = add(new T.SphereGeometry(.055, 16, 12), new T.MeshBasicMaterial({ color: INK }), orbit), halo = add(new T.TorusGeometry(.48, .012, 8, 80), new T.MeshBasicMaterial({ color: INK }), orbit);

  /* labels that follow points in space */
  const labels = [], v3 = new T.Vector3(), label = (html, w, pos, dx = 0, dy = 0, ax = 0) => { const el = document.createElement('span'); el.innerHTML = html; marks.append(el); labels.push({ el, w, pos, dx, dy, ax }); return labels.at(-1); };
  const spot = { 45: [0, -30, .3], 60: [0, -30, .5], 70: [0, 30, .5], 72: [-22, -6, 1], 73: [24, 6, 0], 75: [-24, -4, 1], 77: [-24, 0, 1], 80: [-24, -6, 1] };
  runs.forEach((r, i) => { if (spot[r.h2]) label(`<b>${Math.round(r.rms).toLocaleString('en')} Pa</b> at ${r.h2}%`, 'constellation', () => v3.copy(dots.now[i]), ...spot[r.h2]).small = [45, 72, 80].includes(r.h2); label(`${r.h2}%`, 'line', () => v3.copy(dots.now[i]), 0, 0, .5).inner = true; });
  label('20 windows ago', 'ridges', () => v3.set(-2.6, -.12, 8 * .27), 0, 20, 0); label('Now', 'ridges', () => v3.set(2.6, -.12, 8 * .27), 0, 20, 1);
  label('20 kHz', 'ridges', () => v3.set(-2.6, 0, -8 * .27), -14, 0, 1).wide = true; label('3 kHz', 'ridges', () => v3.set(-2.6, 0, 8 * .27), -14, 0, 1).wide = true;
  label('Now', 'tunnel', () => v3.copy(hoops[0].m.position).add({ x: 0, y: -1, z: 0 }), 0, 22, .5);
  ['simulator', 'stft', 'tcn', 'rl'].forEach((n, k) => label(`<b>${n}</b>`, 'orbit', () => v3.copy(planets[k].position).add({ x: 0, y: -.5, z: .2 }), 0, k > 1 ? 24 : 14, .5));
  if (engine) for (const [n, k] of [['Injector', 'injector'], ['Chamber', 'chamber'], ['Throat', 'throat'], ['Nozzle', 'nozzle']]) { const [x, y, up] = engine.parts[k]; label(n, 'engine', () => v3.set(x, y * up, 0), 0, up * -16, .5).part = k; }
  dots.now = chart.map(() => new T.Vector3());

  /* camera and content for each section: angle, elevation, half width and height that must fit the box */
  const S = {
    star: { az: 0, el: .12, w: 1.22, h: 1.16, star: 1 }, close: { az: .9, el: -.1, w: .9, h: 1, star: 1 },
    engine: { az: .5, el: .3, w: 2.2, h: 1.34 },
    constellation: { az: -.1, el: .06, w: 3.75, h: 1.95 }, line: { az: 0, el: 0, w: 3.2, h: 0 },
    ring: { az: .25, el: .02, w: 2.62, h: 1.5, star: 1 }, ridges: { az: -.2, el: .5, w: 3.45, h: 2.35 },
    tunnel: { az: .05, el: .03, w: 1.22, h: 1.2 }, orbit: { az: 0, el: .42, w: 3.3, h: 1.5, star: .42 }, horizon: { az: -.8, el: .1, w: .62, h: .5, star: 1, low: 1.02 }
  };
  const secs = [...document.querySelectorAll('[data-scene]')].map(el => ({ el, id: el.dataset.scene, view: el.querySelector('.view'), box: null }));
  const st = { heat: .55, swing: .25, thr: 140, half: .215, layers: 3, mod: 2, amp: .002, view: 0 }, cur = { heat: 0, swing: .05, thr: 140, half: .215, amp: .002, mx: 0, my: 0, pos: 0 }, mouse = { x: 0, y: 0 };
  let W = 0, H = 0, time = 0, paused = still, last = 0, need = 3, slow = 0, ratio = 1, level = 0, lost = false, losses = 0, small = false, lineBox;
  const weights = {}, spin = { az: 0, el: 0, taz: 0, tel: 0 }, VIEWS = [[.5, .3, 2.2, 1.34], [.62, .26, 2.2, 1.34], [1.36, .06, .98, .98]], vc = [.5, .3, 2.2, 1.34];

  function measure() { const y = scrollY; for (const s of secs) { const b = s.view.getBoundingClientRect(), r = s.el.getBoundingClientRect(); s.box = { x: b.left + b.width / 2, y: b.top + y + b.height / 2, w: b.width / 2, h: b.height / 2, top: r.top + y }; if (s.id === 'line') { S.line.w = 3.2 * s.box.w / (s.box.w - 15); S_line(s.box, small ? 40 : 64); lineBox = s.box; } } need = 3; }
  function resize() { W = innerWidth; H = innerHeight; small = W < 821; { const v = small ? 1.9 : 1; runs.forEach((r, i) => { chart[i].y = Y(r.rms) * v; }); S.constellation.h = 1.95 * v; S.constellation.w = small ? 3.9 : 3.75; S.constellation.el = small ? 0 : .06; S.orbit.el = small ? .95 : .42; S.orbit.h = small ? 2.4 : 1.5; ringMat.uniforms.gain.value = small ? .5 : 1; } /* never more than about two million pixels, and fewer each time the device falls behind */
    ratio = Math.min(devicePixelRatio || 1, small ? 1.6 : 1.5, Math.sqrt(2e6 / (W * H))) * [1, .7, .5, .35][level]; gl.setPixelRatio(ratio); gl.setSize(W, H, false); uni.px.value = ratio * 1.15; farCam.aspect = W / H; farCam.updateProjectionMatrix(); cam.aspect = W / H; measure(); }

  function frame(ms) {
    requestAnimationFrame(frame); const dt = Math.min(.05, (ms - last) / 1000 || .016); const gap = ms - last; last = ms; if (document.hidden || lost) { slow = 0; return; }
    if (gap > 30 && gap < 3000) slow += gap; else slow = Math.max(0, slow - 25); if (slow > 900 && level < 3) { level++; slow = -300; resize(); }
    if (!paused) time += dt; const k = still ? 1 : 1 - Math.exp(-dt * 5);
    /* where are we between sections */
    let pos = 0; for (let i = 1; i < secs.length; i++) { const u = clamp((H * .98 - (secs[i].box.top - scrollY)) / (H * .8)); if (u > 0) pos = i - 1 + u; }
    const moved = Math.abs(pos - cur.pos) > 1e-4 || Math.abs(scrollY - (cur.y ?? -1)) > .2; cur.pos = pos; cur.y = scrollY;
    let busy = moved || !paused; for (const n of ['heat', 'swing', 'thr', 'half', 'amp']) { const d = st[n] - cur[n]; if (Math.abs(d) > 1e-4) { cur[n] += d * (n === 'heat' ? k * .45 : n === 'amp' ? Math.min(1, k * 2) : k); busy = true; } }
    if (!still) { cur.mx += (mouse.x - cur.mx) * k * .5; cur.my += (mouse.y - cur.my) * k * .5; }
    for (let i = 0; i < 340; i++) { const d = goal[i] - now[i]; if (Math.abs(d) > .002) { now[i] += d * k; busy = true; } } for (let f = 0; f < 17; f++) { const d = tintGoal[f] - tint[f]; if (Math.abs(d) > .004) { tint[f] += d * k; busy = true; } }
    { const g = VIEWS[st.view]; for (let n = 0; n < 4; n++) { const d = g[n] - vc[n]; if (Math.abs(d) > 1e-3) { vc[n] += d * k; busy = true; } else vc[n] = g[n]; } for (const n of ['az', 'el']) { const d = spin['t' + n] - spin[n]; if (Math.abs(d) > 1e-3) { spin[n] += d * Math.min(1, k * 2); busy = true; } } S.engine.az = vc[0] + spin.az; S.engine.el = clamp(vc[1] + spin.el, -1.2, 1.3); S.engine.w = vc[2] * (small && st.view < 2 ? .96 : 1); S.engine.h = vc[3]; }
    if (busy) need = 3; if (need-- <= 0) return;

    const i = Math.min(secs.length - 1, pos | 0), j = Math.min(secs.length - 1, i + 1), t = smooth(pos - i), A = secs[i], B = secs[j], a = S[A.id], b = S[B.id];
    for (const n in S) weights[n] = 0; weights[A.id] += 1 - t; weights[B.id] += t;
    const fit = (s, q) => Math.max(q.w * H / 2 / tan / s.box.w, q.h * H / 2 / tan / s.box.h), low = (s, q) => q.low ? s.box.h * q.low : 0;
    const dist = Math.exp(mix(Math.log(fit(A, a)), Math.log(fit(B, b)), t)), cx = mix(A.box.x, B.box.x, t), cy = mix(A.box.y + low(A, a), B.box.y + low(B, b), t) - scrollY;
    const free = 1 - weights.line, az = mix(a.az, b.az, t) + cur.mx * .16 * free, el = mix(a.el, b.el, t) + cur.my * .1 * free;
    cam.position.set(Math.sin(az) * Math.cos(el) * dist, Math.sin(el) * dist, Math.cos(az) * Math.cos(el) * dist); cam.lookAt(0, 0, 0); cam.near = Math.max(.02, dist * .02); cam.far = dist + 60; cam.setViewOffset(W, H, W / 2 - cx, H / 2 - cy, W, H);
    farCam.rotation.set(-el * .4 - pos * .11, -az * .3 - pos * .16, .1 * pos, 'YXZ');

    uni.t.value = time; uni.heat.value = cur.heat; uni.swing.value = cur.swing;
    const size = mix(a.star || 0, b.star || 0, t); star.visible = size > .004; star.scale.setScalar(size || .001); star.rotation.y = time * .035 + pos * .5;
    const wc = weights.constellation, wl = weights.line, out = clamp(wc + wl); ten.visible = out > .004;
    if (ten.visible) { const m = wl / (wc + wl), p = dots.geometry.attributes.position, c = dots.geometry.attributes.color, ppu = H / 2 / tan / dist;
      runs.forEach((r, n) => { const q = dots.now[n].copy(chart[n]).lerp(row[n], m); q.multiplyScalar(smooth(out)); if (m > 0 && m < 1) q.z += Math.sin(m * Math.PI) * (n % 2 ? .9 : -.6); q.toArray(p.array, n * 3); const hot = m > .5 ? r.nb > cur.thr : r.nb > 140; (hot ? HOT : CALM).toArray(c.array, n * 3); }); p.needsUpdate = c.needsUpdate = true;
      dots.material.uniforms.show.value = out; dots.material.uniforms.sz.value = ratio * Math.max(ppu * mix(.62, 0, m), mix(small ? 38 : 0, small ? 96 : 158, m));
      for (const [L, ids] of [[lineA, five]]) { ids.forEach((n, x) => dots.now[n].toArray(L.geometry.attributes.position.array, x * 3)); L.geometry.attributes.position.needsUpdate = true; L.material.opacity = .55 * wc; }
      wall.position.set((cur.thr - 115) / 50 * 6.4 - 3.2, -12 / ppu, -.05); wall.scale.set(3 / ppu, (lineBox.h * 2 + 24) / ppu * wl, 1); wall.material.opacity = wl; wall.visible = wl > .02; }
    const wr = weights.ring; ring.visible = wr > .004; if (ring.visible) { ring.scale.setScalar(mix(1.8, 1, wr)); ring.rotation.z = -.5 + time * .02; ringMat.uniforms.show.value = wr; const h = cur.half; ringMat.uniforms.half.value = h; ringMat.uniforms.at.value = h + (1 - 2 * h) * (.5 - .5 * Math.cos(time * .22 + 1.9)); }
    const wd = weights.ridges; ridges.visible = wd > .004; if (ridges.visible) { ridges.scale.set(1, Math.max(.001, wd), 1); ridges.position.y = -.35 - (1 - wd) * .8; drawRidges(); const show = clamp(wd * 1.6 - .5); land.forEach(q => q.edge.material.color.lerp(BG, 1 - show)); }
    const wt = weights.tunnel; tunnel.visible = wt > .004; if (tunnel.visible) { const reach = Math.min(20, 1 + 4 * (2 ** st.layers - 1)); hoops.forEach((h, n) => { const g = n < reach ? 1 : 0; h.on += (g - h.on) * clamp(k * (1.4 - n * .04)); if (Math.abs(g - h.on) > .01) need = 3; h.m.material.color.copy(BG).lerp(DIM, .5).lerp(CALM, h.on * (1 - n * .022)).lerp(BG, 1 - wt); h.m.scale.setScalar((1 + .035 * Math.sin(time * 1.6 - n * .55) * h.on) * mix(2.4, 1, smooth(clamp(wt * 1.5 - n * .02)))); }); }
    const wo = weights.orbit; orbit.visible = wo > .004; if (orbit.visible) { orbit.scale.setScalar(Math.max(.001, smooth(wo))); pulse.position.copy(at(time * .32 % 4)); planets.forEach((p, n) => { p.rotation.y = time * .15 + n; }); const m = st.mod; halo.visible = m < 4; if (m < 4) { halo.position.copy(planets[m].position); halo.quaternion.copy(cam.quaternion); } arcs.forEach((q, n) => q.material.color.copy(m === 4 ? INK : CALM)); }

    const we = weights.engine; if (engine) engine.root.visible = we > .004; if (engine?.root.visible) { engine.root.scale.setScalar(Math.max(.001, smooth(we))); if (engine.draw({ amp: cur.amp, view: st.view, freeze: st.freeze, k: still ? 1 : k, time, cam, show: smooth(we) })) need = 3; }

    cam.updateMatrixWorld(); for (const l of labels) { const w = clamp(weights[l.w] * 3 - 2) * ((small && (l.small === false || l.wide)) || (l.part && (st.view === 2 || Math.abs(spin.az) > .5)) ? 0 : 1); if (w < .01) { if (l.shown) { l.el.style.opacity = 0; l.shown = 0; } continue; } l.shown = 1; const p = l.pos().clone(); if (l.w === 'ridges') p.applyMatrix4(ridges.matrixWorld); p.project(cam);
      const x = (p.x + 1) / 2 * W + l.dx, y = (1 - p.y) / 2 * H + l.dy; l.el.style.opacity = w; l.el.style.transform = `translate(${x.toFixed(1)}px,${y.toFixed(1)}px) translate(${-l.ax * 100}%,-50%)`; if (l.inner) { l.el.style.color = '#081016'; l.el.style.fontWeight = 700; l.el.style.fontSize = small ? '13px' : ''; } }
    gl.clear(); gl.render(far, farCam); gl.clearDepth(); gl.render(scene, cam); if (ready) { const r = ready; ready = null; requestAnimationFrame(r); }
  }
  addEventListener('resize', resize); new ResizeObserver(measure).observe(document.getElementById('main')); document.fonts?.ready.then(measure);
  if (matchMedia('(hover:hover)').matches) addEventListener('pointermove', e => { mouse.x = e.clientX / W * 2 - 1; mouse.y = e.clientY / H * 2 - 1; }, { passive: true });
  /* the graphics chip can reset under load or in a background tab: come back lighter, and give up 3D after the third time */
  canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); lost = true; if (++losses > 2) { off?.(); } });
  canvas.addEventListener('webglcontextrestored', () => { if (losses > 2) return; engine?.rebake(); gl.setClearColor(BG); gl.autoClear = false; level = Math.min(3, level + 1); lost = false; resize(); });
  /* let the shaders compile without freezing the page */
  resize(); Promise.race([gl.compileAsync(scene, cam), new Promise(r => setTimeout(r, 4000))]).catch(() => {}).then(() => requestAnimationFrame(frame));
  return {
    set(o) { Object.assign(st, o); need = 3; if (still && 'heat' in o) cur.heat = o.heat; },
    ridges(x, rising) { goal.set(x); for (let f = 0; f < 17; f++) tintGoal[f] = rising.has(f) ? 1 : 0; need = 3; },
    spin(dx, dy) { if (dx === null) { spin.taz = spin.tel = 0; } else { spin.taz += dx; spin.tel = clamp(spin.tel + dy, -1.3, 1); } need = 3; },
    get paused() { return paused; }, pause(v) { paused = v; need = 3; }
  };
}
