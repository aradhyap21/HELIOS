/* The simulator page: the shared 3D world with only the engine in it. The simulation starts first and never waits for the 3D. */
import { load, untilLoaded, lazyWorld } from './load.js';
const $ = id => document.getElementById(id), still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const world = lazyWorld({ canvas: $('sky'), marks: $('marks'), runs: [], wave: { hi: [0, 0], lo: [0, 0] }, still }, ['./chamber.js'], async () => ({ chamber: (await load('./chamber.js')).createChamber }));
const { simulate } = await untilLoaded(() => load('./sim.js', ['./engine.js', './models.js']), () => { $('verdict').textContent = 'The simulation could not load. It will try again when you are back online.'; });
simulate(world); document.documentElement.classList.remove('waiting');
