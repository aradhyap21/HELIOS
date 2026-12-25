# RL - Constrained Control Policy

## Purpose
This component implements a reinforcement learning controller that suppresses combustion instability by adjusting engine parameters based on TCN predictions. It forms the closed-loop control element that takes model predictions and determines safe actuator commands.

## What you need to build

- [ ] Gymnasium-compatible environment wrapping /simulator
  - Observation space: TCN probability + engine state variables
  - Action space: bounded adjustments to mixture ratio and injector phasing
  - Reward function: penalize instability magnitude and actuator effort

- [ ] Constrained RL agent using Stable-Baselines3 with safety bounds
  - Hard limits on action outputs (cannot violate safety constraints)
  - PPO with constraint penalties or Lagrangian method

- [ ] Training script
  - Curriculum learning: start with mild instability cases
  - Logging of constraint violation rate during training

- [ ] Evaluation script
  - Measures constraint violation rate across episodes (must be 0%)
  - Reports mean episode reward, instability suppression rate

## Interface Contract

**INPUT (from tcn component):**
- `instability_prob`: float32, value in [0, 1], probability of instability within next 80-120ms
- `confidence`: float32, confidence in prediction [0, 1]

**CURRENT ENGINE STATE (from simulator wrapper):**
- `p_chamber`: float32, chamber pressure in bar
- `throttle`: float32, throttle level in %
- `mixture_ratio`: float32, current O/F ratio

**OUTPUT (to simulator):**
- Returns: `dict` with keys:
  - `delta_mixture_ratio`: float32, adjustment to O/F ratio in [-0.5, +0.5]
  - `delta_injector_phase`: float32, phase adjustment in degrees [-10.0, +10.0]
  - `action_timestamp`: float64, time of action generation

**Any change to this contract MUST be discussed with the team before merging.**

## What to learn first

1. Reinforcement learning basics (Sutton & Barto RL Book - Chapter 13 on constrained RL)
2. Constrained Markov Decision Processes: Altman, E. (1999)
3. Stable-Baselines3 documentation: https://stable-baselines3.readthedocs.io/
4. Safety in RL: https://arxiv.org/abs/2010.14603
5. Gymnasium custom environments: https://gymnasium.farama.org/

## Status
Status: working. `env.py` (Gymnasium), `safety.py` (hard limits applied to every command), `train.py` (PPO with a curriculum), `evaluate.py` (against no control and a simple rule).

- The limits are enforced by the filter, not learned, so the violation rate is 0 for any policy.
- The policy sees only the TCN output and engine state. The true amplitude is used in the reward alone.

## Owner
Owner: [PESUDO VIGGA]