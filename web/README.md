# HELIOS web pages

- `index.html`: the project page.
- `simulator.html`: the 3D engine simulator, a page of its own.

No build step. The pages use JavaScript modules, so serve the folder instead of opening the file:

```bash
python -m http.server 8000 --directory web
```

Then open http://localhost:8000/simulator.html.

| File | What it does |
|---|---|
| `engine.js` | The closed loop in the browser: chamber physics, spectra, network, controllers, safety limits |
| `models.js` | Weights of `tcn_sim.pt` and `ppo_controller.zip`; after retraining run `python -m web.export_models` |
| `chamber.js` | The 3D engine |
| `sim.js` | Scenarios, sliders and read-outs |
| `scene.js`, `app.js` | The 3D world and behaviour of the project page |
| `load.js` | Late loading of the heavy files, with retries and a stand-in until the 3D is ready |

`engine.js` repeats the constants of `simulator/config.py` and the limits of `rl/safety.py`. Change both together.

`app.js` and `wave.js` hold a reduced extract of the Stanford recordings by Akoush, Vignat, Finley, Chung and Ihme
(doi 10.25740/fs912pm2448), CC BY-NC-SA 4.0. Libraries and fonts keep their licences in `vendor/` and `fonts/`.
