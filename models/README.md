# Trained models and results

All scores are on data kept out of training. "Warned" is the share of coming
instabilities (within 100 ms) flagged while the engine was still quiet.

| File | Trained on | Use |
|---|---|---|
| `tcn_sim.pt` | 1,200 simulated runs | predictor in the closed loop |
| `ppo_controller.zip` | the simulator with `tcn_sim.pt` in the loop | controller |
| `linear_real.npz` | 123 Stanford recordings | **recommended for the real data** |
| `tcn_real.pt` | the same 123 recordings | network for the real data |
| `tcn_real230.pt`, `tcn_real305.pt` | one combustor length each | transfer test only |
| `tcn_synthetic.pt` | random patterns (`tcn/synthetic_data.py`) | pipeline check only |

## Stanford recordings: 41 unseen recordings, 953 onsets ahead

| Model | Warned | False alarms | AUC, still quiet | Accuracy, all samples |
|---|---|---|---|---|
| Logistic regression | 80% | 3.8% | 0.977 | 95.7% (at 0.5) |
| TCN | 74% | 3.8% | 0.966 | 95.5% |
| Loudest band | 56% | 3.8% | 0.932 | |

At its default threshold of 0.5 the logistic model warns of 65% with 2.0% false
alarms; the table lowers the threshold to match the TCN's false alarms.
Five other network variants were compared on the validation recordings and
none had a lower loss than logistic regression.

**Do not use these on another combustor without new data.** Trained on the
305 mm chamber and tested on 230 mm, the TCN warned of 7%. The other way round
it raised no alarm at all, not even on fully unstable flames.

## Simulator: 400 unseen runs, 2,193 onsets ahead

`tcn_sim.pt` warned of 83% with 1.6% false alarms (AUC 0.988). A loudness
threshold with the same false alarms warned of 8%.

## Controller: 400 unseen transients, 157 unstable without control

| Controller | Suppressed | Ever above 5% | Limit violations |
|---|---|---|---|
| None | 0% | 53% | 0 |
| Hand-written rule | 98.7% | 24% | 0 |
| PPO | 99.4% | 6% | 0 |

One training seed. PPO uses about twice the mixture correction of the rule.
Limits are enforced by `rl/safety.py`, whatever the policy asks for. Signal
processing, TCN and controller together took 2.8 ms on average, 3.0 ms at p99.

The controller was tested in simulation only. The simulator describes an
illustrative rocket chamber, not Stanford's burner or a real engine.

## Reproduce

    python -m tcn.train --data-source sim --epochs 25 --batch-size 256 --lr 2e-3 --patience 6
    python -m tcn.lookahead --data-source sim
    python -m rl.train && python -m rl.evaluate
    python -m tcn.download_data && python -m tcn.real_cache      # 12.3 GB
    python -m tcn.train --data-source real --epochs 30 --batch-size 256 --patience 6   # also real230, real305
    python -m tcn.linear
    python -m tcn.lookahead --data-source real                   # add --transfer for the other chamber

## Data licence

The recordings are by Akoush, Vignat, Finley, Chung and Ihme, Stanford Digital
Repository, https://doi.org/10.25740/fs912pm2448, CC BY-NC-SA 4.0 (credit, no
commercial use, share alike). Please also cite their paper in Combustion and
Flame (2025). The models trained on them are shared under the same terms.
