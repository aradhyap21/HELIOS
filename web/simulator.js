/* The simulator page: the shared 3D world with only the engine in it. */
import { createWorld } from './scene.js';
import { createChamber } from './chamber.js';
import { simulate } from './sim.js';
const $ = id => document.getElementById(id), still = matchMedia('(prefers-reduced-motion: reduce)').matches;
let world = { set() {}, spin() {} };
try { world = createWorld({ canvas: $('sky'), marks: $('marks'), runs: [], wave: { hi: [0, 0], lo: [0, 0] }, still, chamber: createChamber, off: () => document.documentElement.classList.add('nogl'), ready: () => document.documentElement.classList.remove('loading') }); } catch (e) { console.warn('3D is off:', e.message); document.documentElement.classList.add('nogl'); document.documentElement.classList.remove('loading'); }
simulate(world);
