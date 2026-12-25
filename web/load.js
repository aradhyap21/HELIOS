/* Loads the heavy parts late and safely: each file is fetched with retries, and a failure never stops the page. */
const wait = ms => new Promise(r => setTimeout(r, ms)), root = document.documentElement;

async function fetched(url) {
  for (let n = 0; ; n++) {
    const stop = new AbortController(), t = setTimeout(() => stop.abort(), 20000);
    try { const r = await fetch(new URL(url, import.meta.url), { signal: stop.signal }); if (!r.ok) throw Error(r.status); await r.arrayBuffer(); return; }
    catch (e) { if (n === 2) throw e; await wait(700 * 3 ** n); } finally { clearTimeout(t); }
  }
}
/* fetch the files first, then run the module; a second import uses a new address because browsers may remember a failed one */
export async function load(url, needs = []) {
  await Promise.all([url, ...needs].map(fetched)).catch(() => {}); // even then, let the import have the last word
  try { return await import(url); } catch { await wait(500); return import(url + '?again'); }
}
/* keep trying whenever the connection returns */
export async function untilLoaded(job, failed) {
  for (;;) { try { return await job(); } catch (e) { console.warn('Could not load:', e.message); failed?.(); await new Promise(r => addEventListener('online', r, { once: true })); } }
}
/* run once an element is within a screen or so */
export const near = (el, fn) => new IntersectionObserver((x, o) => { if (x.some(e => e.isIntersecting)) { o.disconnect(); fn(); } }, { rootMargin: '120% 0px' }).observe(el);
export const idle = fn => (window.requestIdleCallback || (f => setTimeout(f, 60)))(fn, { timeout: 600 });

/* stands in for the 3D world until it has loaded, and hands over everything set in the meantime */
export function lazyWorld(options, needs, extra) {
  let real, rising, paused = options.still; const state = {}, flat = v => { root.classList.toggle('nogl', v); root.classList.remove('loading'); };
  idle(async () => {
    const parts = await untilLoaded(async () => [await load('./scene.js', ['./vendor/three-0.187.min.js', ...needs]), await extra?.()], () => flat(true));
    try { real = parts[0].createWorld({ ...options, ...parts[1], off: () => flat(true), ready: () => flat(false) }); real.set(state); if (rising) real.ridges(...rising); if (paused !== real.paused) real.pause(paused); }
    catch (e) { real = null; console.warn('3D is off:', e.message); flat(true); }
  });
  return { set(o) { Object.assign(state, o); real?.set(o); }, ridges(...a) { rising = a; real?.ridges(...a); }, spin(...a) { real?.spin(...a); }, get paused() { return paused; }, pause(v) { paused = v; real?.pause(v); } };
}
