# Integration - Closed-Loop System Orchestration

## Purpose
This component integrates all four modules into one closed-loop system: simulator -> signal -> tcn -> rl -> simulator. It orchestrates the full pipeline, logs intermediate outputs, and validates end-to-end behavior under realistic timing constraints.

## What you need to build

- [ ] Full closed-loop script
  - `run_closed_loop()` executes one full iteration
  - Loop continues for N steps or until stability threshold reached

- [ ] Logging setup
  - Record simulator output, signal features, TCN predictions, RL actions
  - Save logs in structured format for debugging and analysis

- [ ] Latency-budget script
  - Times each stage of the loop
  - Reports total latency against 80-120ms prediction window

- [ ] Integration testing
  - Smoke tests for end-to-end pipeline
  - Mock components for isolated testing

## Interface Contract

**INPUT (from RL component):**
- `delta_mixture_ratio`: float32, adjustment to O/F ratio in [-0.5, +0.5]
- `delta_injector_phase`: float32, phase adjustment in degrees [-10.0, +10.0]

**SIMULATOR INPUT (from integration step):**
- `p_chamber`: float32, chamber pressure in bar
- `throttle`: float32, throttle level in %
- `temp`: float32, propellant temperature in K
- `mixture_ratio`: float32, O/F ratio

**OUTPUT (to simulator):**
- `action`: dict with updated engine parameters
- `timestamp`: float64, simulation time of action

**Any change to this contract MUST be discussed with the team before merging.**

## What to learn first

1. System integration patterns
2. Event-driven architecture
3. Real-time logging best practices
4. Latency analysis and budgeting
5. End-to-end testing methodology

## Status
Status: working. `loop.py` (closed loop), `run.py` (`run_closed_loop`, NPZ logs, latency report).

- Chamber pressure is MPa in the simulator contract and bar in the rl contract; `loop.py` converts.
- `python -m integration.run --log data/logs/run.npz` compares the controller with no control.

## Owner
Owner: [LEAD_NAME]