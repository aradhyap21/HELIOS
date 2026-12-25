# Combustion Instability Prediction & Control System

Website: https://aradhyap21.github.io/HELIOS/ and
[3D engine simulator](https://aradhyap21.github.io/HELIOS/simulator.html)

## Data Flow
`simulator` -> preprocessing -> `signal` (STFT) -> `tcn` (Predictor) -> `rl` (Controller) -> `simulator`

## Status
All five components work together in simulation. Results, limits and the
commands to reproduce them: `models/README.md`.

- `python -m integration.run` runs the closed loop with and without control
- `pytest` runs all tests
- `python -m http.server 8000 --directory web` serves the project page and, at
  `/simulator.html`, the 3D engine simulator (see `web/README.md`)

## Branching Strategy
- Feature branches named `feature/folder-member` (e.g. `feature/simulator-priya`)
- Merges to main via PR with review required

## Environment Setup
- Python 3.9+ with venv
- `python -m venv ./env`
- `source env/bin/activate`

## Contribution Rules
1. Branch from main
2. Stay within assigned folder hierarchy
3. Use shared documentation in `/docs`
4. Coordinate cross-folder changes through `integration` folder PRs

## Licence
The code is under the MIT licence (`LICENSE`). Models and extracts made from the
Stanford recordings are CC BY-NC-SA 4.0, for non-commercial use only; see
`THIRD_PARTY.md`.
