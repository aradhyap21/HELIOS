# Simulator - Galerkin Combustion Chamber Physics

## Purpose
This component implements a Galerkin-based modal decomposition model of rocket engine combustor acoustics. It simulates chamber pressure dynamics to generate synthetic instability data that feeds the signal processing pipeline. Without this simulator, the team would have no controlled data source for training the TCN predictor and RL controller.

## What you need to build

- [ ] Galerkin modal decomposition model of chamber acoustics (start with 5-10 modes)
- [ ] Parametric inputs: chamber pressure (MPa), throttle level (0-100%), propellant temperature (K), mixture ratio (O/F ratio)
- [ ] Output function: `simulate(p_chamber, throttle, temp, mixture_ratio, sample_rate) -> pressure_time_series`
- [ ] Batch generation script: `generate_dataset(n_samples, output_dir) -> saves NPZ files with stable/unstable labels`
- [ ] Validation script: `validate_spectrograms() -> compares output to published literature spectrograms`

## Interface Contract

**INPUT (for predict_pipeline function):**
- `p_chamber`: float, chamber pressure in MPa, range [1.0, 20.0]
- `throttle`: float, throttle level in %, range [10.0, 100.0]
- `temp`: float, propellant temperature in Kelvin, range [273.0, 373.0]
- `mixture_ratio`: float, O/F mass ratio, range [1.5, 3.5]
- `sample_rate`: int, samples per second, range [>= 60000] (Nyquist for 30kHz limit)

**OUTPUT (from predict_pipeline function):**
- Returns: `dict` with keys:
  - `pressure`: float32 numpy array, shape `(n_samples,)`, pressure in bar
  - `metadata`: dict with `stable` (bool), `modes` (list of active mode indices), `timestamp` (float, seconds)

**Any change to this contract MUST be discussed with the team before merging.**

## What to learn first

1. Thermoacoustic basics: [Problems in Nonlinear Thermoacoustics](https://arc.aiaa.org/doi/10.2514/6.2016-0579)
2. Galerkin methods: [Modal Decomposition for Combustion Dynamics](https://combustion.org/)
3. Python numerical integration: `scipy.integrate.solve_ivp` documentation
4. Nyquist-Shannon sampling: understand minimum sample rate requirements

## Status
Status: working. An eight-mode Galerkin model with a time-lagged flame, integrated as averaged amplitude equations (`model.py`), batch generation (`generate.py`) and validation (`validate.py`).

- `python -m simulator.validate` checks the spectral peak against theory and the growth rates against a direct integration of the delay equation. No published spectrogram of this chamber exists to compare with: its parameters are illustrative, not fitted to an engine.
- `simulate(...)` also takes `duration` and `seed`; `Chamber` can be advanced step by step while parameters change.

## Owner
Owner: [PHYSICS_PERSON_NAME]