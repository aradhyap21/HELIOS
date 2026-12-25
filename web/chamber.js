/* The 3D engine: a thrust chamber built from code. Wall, copper liner, injector, manifolds and nozzle
   are meshes; the burning gas is a volume whose colour follows the pressure of the first cross-chamber mode. */
import * as T from './vendor/three-0.187.min.js';

const CUT0 = 25 * Math.PI / 180, OPEN = 125 * Math.PI / 180, TAU = Math.PI * 2;
/* inner radius along the axis, injector at -1.3, throat at .42, exit at 1.75 */
const inner = y => { if (y < -.15) return .62; if (y < .42) { const u = (y + .15) / .57; return .62 + (.26 - .62) * u * u * (3 - 2 * u); } const u = (y - .42) / 1.33; return .26 + .62 * Math.pow(u, .72) * (1.12 - .12 * u) * Math.min(1, .55 + u * 3); };

export function createChamber({ gl, noise, uni }) {
  const root = new T.Group(), g = new T.Group(); g.rotation.z = -Math.PI / 2; root.add(g);
  /* studio light: a few bright panels baked into a reflection map */
  const studio = new T.Scene(), panel = (x, y, z, w, h, c, k) => { const m = new T.Mesh(new T.PlaneGeometry(w, h), new T.MeshBasicMaterial({ color: new T.Color(c).multiplyScalar(k), side: T.DoubleSide })); m.position.set(x, y, z); m.lookAt(0, 0, 0); studio.add(m); };
  studio.add(new T.Mesh(new T.SphereGeometry(20, 24, 12), new T.MeshBasicMaterial({ color: '#0b0f14', side: T.DoubleSide })));
  panel(-2, 9, 5, 14, 4, '#eaf4ff', 11); panel(6, 1, 9, 5, 8, '#cfe6ff', 6); panel(-3, -1, 10, 4, 5, '#dcecff', 3.5); panel(-10, 0, 4, 3, 9, '#9fd8ff', 2.2); panel(2, -9, 5, 12, 2, '#ffb49a', 1.5); panel(0, 4, -10, 16, 3, '#ffffff', 2.4);
  const mats = []; let env, target; const bake = () => { const b = new T.PMREMGenerator(gl); target = b.fromScene(studio, .02); env = target.texture; b.dispose(); for (const m of mats) m.envMap = env; }; bake();

  const clip = new T.Plane(new T.Vector3(-1, 0, 0), 9), metal = (color, rough, metalness = 1, extra = {}) => { const m = new T.MeshStandardMaterial({ color, roughness: rough, metalness, envMap: env, clippingPlanes: [clip], ...extra }); mats.push(m); return m; };
  const steel = metal('#cdd6dd', .36), dark = metal('#7f8a94', .4), copper = metal('#c98058', .33, 1, { side: T.DoubleSide, emissive: '#ff4a26', emissiveIntensity: 0 }), rim = metal('#dfe6ec', .3, 1, { side: T.DoubleSide }), brass = metal('#c7a36a', .32), blue = metal('#7ea9bd', .3);
  const put = (geo, mat, to = g) => { const m = new T.Mesh(geo, mat); to.add(m); return m; };

  /* wall in two pieces: the body, and a lid over the opening */
  const ys = Array.from({ length: 90 }, (_, i) => -1.3 + i / 89 * 3.05), wall = y => inner(y) + (y < -.1 ? .085 : y < .7 ? .085 - .035 * (y + .1) / .8 : .05);
  const outerGeo = (a, len) => { const seg = Math.round(720 * len / TAU), geo = new T.LatheGeometry(ys.map(y => new T.Vector2(wall(y), y)), seg, a, len), p = geo.attributes.position, n = ys.length;
    for (let i = 0; i <= seg; i++) for (let j = 0; j < n; j++) { const k = i * n + j, phi = a + len * i / seg, y = ys[j], amt = Math.min(1, Math.max(0, (y - .62) * 3)) * Math.min(1, (1.72 - y) * 20 + .2), s = 1 + .02 * amt * (Math.abs(Math.cos(phi * 60)) - .3); p.setX(k, p.getX(k) * s); p.setZ(k, p.getZ(k) * s); }
    geo.computeVertexNormals(); return geo; };
  const innerGeo = (a, len) => new T.LatheGeometry(ys.map(y => new T.Vector2(inner(y), y)), Math.round(160 * len / TAU), a, len);
  put(outerGeo(CUT0, TAU - OPEN), steel); put(innerGeo(CUT0, TAU - OPEN), copper);
  const lid = new T.Group(); g.add(lid); put(outerGeo(CUT0 - OPEN, OPEN), steel, lid); put(innerGeo(CUT0 - OPEN, OPEN), copper, lid);
  { const s = new T.Shape(); ys.forEach((y, i) => i ? s.lineTo(wall(y), y) : s.moveTo(wall(y), y)); [...ys].reverse().forEach(y => s.lineTo(inner(y), y)); const cap = new T.ShapeGeometry(s); for (const a of [CUT0, CUT0 - OPEN]) put(cap, rim).rotation.y = a - Math.PI / 2; }

  /* rings with bolts; those on the wall stop at the opening, their other part belongs to the lid */
  const ring = (y, r, h, t, mat = dark) => { const prof = [[r, y - h / 2], [r + t, y - h / 2], [r + t, y + h / 2], [r, y + h / 2], [r, y - h / 2]].map(q => new T.Vector2(...q)); put(new T.LatheGeometry(prof, 130, CUT0, TAU - OPEN), mat); put(new T.LatheGeometry(prof, 70, CUT0 - OPEN, OPEN), mat, lid); const cap = new T.ShapeGeometry(new T.Shape(prof)); for (const a of [CUT0, CUT0 - OPEN]) put(cap, rim).rotation.y = a - Math.PI / 2; };
  ring(-1.23, .7, .1, .1); ring(-.2, .7, .05, .035); ring(1.72, wall(1.72), .06, .03);
  const m4 = new T.Matrix4(), bolts = (n, r, y, h, a0, len, to) => { const geo = new T.CylinderGeometry(.021, .021, h, 6), list = []; for (let i = 0; i < n; i++) { const a = (i + .5) / n * TAU, rel = ((a - a0) % TAU + TAU) % TAU; if (rel < len) list.push(a); } const im = new T.InstancedMesh(geo, steel, list.length); list.forEach((a, i) => im.setMatrixAt(i, m4.makeTranslation(Math.sin(a) * r, y, Math.cos(a) * r))); to.add(im); };
  bolts(30, .755, -1.23, .19, CUT0, TAU - OPEN, g); bolts(30, .755, -1.23, .19, CUT0 - OPEN, OPEN, lid);
  put(new T.CylinderGeometry(.8, .8, .1, 128), dark).position.y = -1.35;
  put(new T.CylinderGeometry(.615, .615, .03, 96), copper).position.y = -1.285;

  /* injector posts, dome, feed lines, gimbal */
  { const at = [[0, 0]]; for (const [n, r] of [[7, .15], [14, .29], [21, .425], [28, .55]]) for (let i = 0; i < n; i++) at.push([Math.sin(i / n * TAU) * r, Math.cos(i / n * TAU) * r]); const im = new T.InstancedMesh(new T.CylinderGeometry(.021, .026, .1, 14), brass, at.length); at.forEach(([x, z], i) => im.setMatrixAt(i, m4.makeTranslation(x, -1.23, z))); g.add(im); }
  put(new T.LatheGeometry(Array.from({ length: 24 }, (_, i) => { const a = i / 23 * Math.PI / 2; return new T.Vector2(.66 * Math.cos(a) + .001, -1.4 - .36 * Math.sin(a)); }), 96), steel).material = metal('#aeb8c1', .28, 1, { side: T.DoubleSide });
  put(new T.CylinderGeometry(.13, .17, .3, 40), dark).position.y = -1.86; put(new T.SphereGeometry(.15, 32, 20), steel).position.y = -2.03;
  const tube = (pts, r, mat, to = g) => put(new T.TubeGeometry(new T.CatmullRomCurve3(pts.map(p => new T.Vector3(...p))), 60, r, 20), mat, to);
  /* oxidiser into the dome, from above (-x is up) and behind */
  tube([[-.42, -1.6, -.12], [-.72, -1.72, -.16], [-.92, -1.62, -.3], [-1, -1.2, -.42], [-1, -.5, -.5]], .095, blue); { const f = put(new T.CylinderGeometry(.16, .16, .06, 40), dark); f.position.set(-1, -.5, -.5); }
  /* fuel runs round the nozzle first, cooling it, then up to the injector */
  { const y = 1.12, r = wall(y) + .075, arc = (a, l, to) => { const m = put(new T.TorusGeometry(r, .075, 18, Math.round(110 * l / TAU), l), brass, to); m.rotation.set(Math.PI / 2, 0, 0); m.rotation.order = 'YXZ'; m.rotation.y = a - Math.PI / 2; m.position.y = y; };
    arc(CUT0, TAU - OPEN, g); arc(CUT0 - OPEN, OPEN, lid);
    tube([[.55, y, -.62], [.86, .86, -.55], [.92, .2, -.42], [.88, -.7, -.3], [.8, -1.22, -.2], [.64, -1.36, -.12]], .06, brass); }

  /* smooth 3D noise from one small texture, so each step of the march costs two lookups */
  const noiseTex = (() => { const n = 128, h = new Uint8Array(n * n), d = new Uint8Array(n * n * 2); let s = 7; for (let i = 0; i < n * n; i++) h[i] = (s = s * 48271 % 2147483647) >> 8 & 255; for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const i = y * n + x; d[i * 2] = h[i]; d[i * 2 + 1] = h[(y + 17) % n * n + (x + 37) % n]; } const t = new T.DataTexture(d, n, n, T.RGFormat); t.wrapS = t.wrapT = T.RepeatWrapping; t.minFilter = t.magFilter = T.LinearFilter; t.needsUpdate = true; return t; })();
  const FAST = 'uniform sampler2D nz;float nt(vec3 p){vec3 i=floor(p),f=p-i;f=f*f*(3.-2.*f);vec2 r=textureLod(nz,(i.xy+vec2(37.,17.)*i.z+f.xy+.5)/128.,0.).rg;return mix(r.x,r.y,f.z)*1.7-.85;}';
  /* the gas: fixed-step march through a body that follows the inner wall and runs on as the plume */
  const RAD = `float R(float y){if(y<-.15)return .6;if(y<.42){float u=(y+.15)/.57;return mix(.6,.25,u*u*(3.-2.*u));}if(y<1.75){float u=(y-.42)/1.33;return .25+.61*pow(u,.72)*(1.12-.12*u)*min(1.,.55+u*3.);}return .86+.05*sin((y-1.75)*2.6)*exp(-(y-1.75)*.5)-(y-1.75)*.06;}`;
  const END = 4.3, by = Array.from({ length: 110 }, (_, i) => -1.24 + i / 109 * (END + 1.24)), rad = y => y < 1.75 ? inner(y) * .985 - .004 : .86 + .05 * Math.sin((y - 1.75) * 2.6) * Math.exp(-(y - 1.75) * .5) - (y - 1.75) * .06;
  const gasU = { t: { value: 0 }, amp: { value: 0 }, turn: { value: 0 }, nz: { value: noiseTex }, on: { value: 1 }, eye: { value: new T.Vector3() } };
  const gas = put(new T.LatheGeometry(by.map(y => new T.Vector2(rad(y), y)), 96), new T.ShaderMaterial({ uniforms: gasU, transparent: true, depthWrite: false, blending: T.AdditiveBlending,
    vertexShader: 'varying vec3 p;void main(){p=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
    fragmentShader: FAST + RAD + `varying vec3 p;uniform vec3 eye;uniform float t,amp,turn,on;
     float J(float r){float x=1.8412*r;return x*.5*(1.-x*x*.125+x*x*x*x*.0052);}
     void main(){vec3 d=normalize(p-eye),q=p;float L=p.y>1.7?1.9:1.35,h=L/14.;vec2 tc=vec2(sin(turn),cos(turn));q+=d*h*fract(sin(dot(gl_FragCoord.xy,vec2(12.99,78.23)))*43758.5);vec3 c=vec3(0.);
      float hot=clamp(amp/.05,0.,1.6);
      for(int i=0;i<14;i++){float y=q.y,r=length(q.xz),w=R(y);float in_=smoothstep(1.,.86,r/w)*step(-1.24,y)*step(y,${END.toFixed(1)});
       if(in_>.01){vec3 s=vec3(q.x*5.,q.y*1.9-t*4.2,q.z*5.);float f=nt(s)+.5*nt(s*2.1+3.);
        float mode=J(r/.62)*dot(q.xz,tc)/max(r,.001)*1.72*smoothstep(.75,-.35,y);
        float push=mode*min(hot,1.3);
        float core=smoothstep(-1.24,-.75,y),den=(.55+.75*f)*mix(.35,1.,core);
        float th=exp(-pow((y-.42)*2.6,2.))*1.6;
        vec3 calm=mix(vec3(.04,.26,.66),vec3(.36,.8,1.),clamp(.45+f*.8,0.,1.)),warm=mix(vec3(.75,.12,.05),vec3(1.,.62,.32),clamp(.45+f*.8,0.,1.));
        vec3 k=mix(calm,warm,clamp(hot*.2+push*1.25+smoothstep(-.2,1.7,y)*hot*.25,0.,1.));
        float bright=(.62+th)*max(den,0.)*max(.12,1.+push*.85);
        if(y>1.75){float z=y-1.75,sh=pow(.5+.5*cos(z*5.2-.6),6.)*smoothstep(.55,.0,r)*exp(-z*.55);bright=(.16*max(den,0.)+sh*1.5)*exp(-z*.95)*smoothstep(1.,.35,r/w);}
        c+=k*bright*in_*h;}
       q+=d*h;}
      gl_FragColor=vec4(c*1.45*on,1.);}` })); gas.renderOrder = 2;

  /* pressure across the chamber, for the cross-section view */
  const slice = put(new T.CircleGeometry(.615, 96), new T.ShaderMaterial({ uniforms: gasU, transparent: true, side: T.DoubleSide,
    vertexShader: 'varying vec2 q;void main(){q=position.xy/.615;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
    fragmentShader: FAST + `varying vec2 q;uniform float t,amp,turn,on;float J(float r){float x=1.8412*r;return x*.5*(1.-x*x*.125+x*x*x*x*.0052);}
     void main(){float r=length(q),hot=clamp(amp/.05,0.,1.6),m=J(r)*1.72*cos(atan(q.x,-q.y)-turn),v=m*min(hot,1.25),f=nt(vec3(q*4.,t*.8))+.5*nt(vec3(q*9.,t*1.3));
      vec3 mid=vec3(.07,.13,.18)+vec3(.1,.2,.27)*f*.5;vec3 c=v>0.?mix(mid,vec3(1.,.42,.33),smoothstep(0.,.85,v)):mix(mid,vec3(.5,.86,1.),smoothstep(0.,.85,-v));
      float lines=smoothstep(.05,.0,abs(fract(m*4.+.5)-.5)/ (fwidth(m*4.)+.0001)*.05)*min(hot,1.)*.28;c+=lines;gl_FragColor=vec4(c,1.-on);}` })); slice.rotation.x = Math.PI / 2; slice.position.y = -.62; slice.renderOrder = 1;
  const local = new T.Vector3(), warmC = new T.Color('#c98058');
  let open = 1, cross = 0, own = 0, was = 0;
  return { root, rebake: bake, parts: { injector: [-1.4, .86, -1], chamber: [-.55, .8, 1], throat: [.44, .66, 1], nozzle: [1.3, 1.02, -1] },
    /* view: 0 cutaway, 1 closed, 2 cross-section */
    draw({ amp, view, freeze, k, time, cam, show }) {
      if (!freeze) own += Math.max(0, Math.min(.1, time - was)); was = time; time = own; gasU.t.value = own;
      open += ((view === 1 ? 0 : 1) - open) * k; cross += ((view === 2 ? 1 : 0) - cross) * k; const heat = Math.min(1.6, amp / .05);
      lid.visible = open < .995; lid.position.set(-open * open * 1.3, 0, open * open * .9); lid.scale.setScalar(1 - .999 * open ** 3);
      clip.constant = 2.3 - cross * 2.92 + (1 - cross) * 3; gasU.on.value = (1 - cross) * show; slice.visible = cross > .02; gas.visible = cross < .98;
      gasU.amp.value = amp; gasU.turn.value = time * 3.1; copper.emissiveIntensity = .22 * heat; copper.color.setHex(0x6d5a54).lerp(warmC, Math.min(1, heat));
      root.position.set(0, Math.sin(time * 61) * heat * .011, Math.sin(time * 47 + 1) * heat * .008); root.updateMatrixWorld(true); gasU.eye.value.copy(g.worldToLocal(local.copy(cam.position)));
      return Math.abs(open - (view === 1 ? 0 : 1)) + Math.abs(cross - (view === 2 ? 1 : 0)) > .002;
    } };
}
