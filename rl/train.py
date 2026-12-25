"""Train the PPO controller with the trained TCN inside the loop.

Training from scratch forgot the mild cases when the hard ones arrived, and
ended behind the hand-written rule.  So the policy first imitates that rule
(``imitate``), then PPO improves on it with small, bounded updates.

The curriculum starts with transients that turn mildly unstable and widens to
all of them.  Limits are enforced by rl.safety, not learned.

Run:  python -m rl.train --tcn models/tcn_sim.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from integration.loop import load_predictor
from rl.controllers import rule
from rl.env import CombustionEnv, from_observation, to_action

DEFAULT_TCN = Path("models/tcn_sim.pt")
DEFAULT_OUT = Path("models/ppo_controller.zip")
CURRICULUM = [(0.0, (-20.0, 12.0)), (0.25, (-40.0, 28.0)), (0.5, (-60.0, 45.0))]


class Curriculum(BaseCallback):
    """Widens the scenarios and logs the constraint violation rate."""

    def __init__(self) -> None:
        super().__init__()
        self.stage = -1
        self.violations = self.steps = 0

    def _on_step(self) -> bool:
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done:
                self.violations += info["violations"]
                self.steps += info["episode"]["l"]
        if self.steps:
            self.logger.record("safety/violation_rate", self.violations / self.steps)
        return True

    def _on_rollout_start(self) -> None:
        progress = self.num_timesteps / self.model._total_timesteps
        stage = max(i for i, (start, _) in enumerate(CURRICULUM) if progress >= start)
        if stage != self.stage:
            self.stage = stage
            self.training_env.env_method("set_growth_range", *CURRICULUM[stage][1])
            print(f"[curriculum] stage {stage + 1}: growth {CURRICULUM[stage][1]} 1/s", flush=True)


def imitate(model: PPO, env, rounds: int = 4, steps: int = 240, epochs: int = 60) -> float:
    """Fit the policy mean to the rule on states both of them visit."""
    env.env_method("set_growth_range", *CURRICULUM[-1][1])
    X, Y, obs = [], [], env.reset()
    optimiser = torch.optim.Adam(model.policy.parameters(), lr=1e-3)
    for r in range(rounds):
        for _ in range(steps):
            target = np.array([to_action(*rule(from_observation(o))) for o in obs], np.float32)
            X.append(obs.copy())
            Y.append(target)
            act = target if r == 0 else model.predict(obs, deterministic=False)[0]
            obs, *_ = env.step(act)
        x, y = torch.as_tensor(np.concatenate(X)), torch.as_tensor(np.concatenate(Y))
        for _ in range(epochs):
            for i in torch.randperm(len(x)).split(256):
                loss = ((model.policy.get_distribution(x[i]).distribution.mean - y[i]) ** 2).mean()
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
    return float(loss)


def train(tcn=DEFAULT_TCN, out=DEFAULT_OUT, steps=200_000, n_envs=4, seed=0) -> Path:
    make = lambda: CombustionEnv(load_predictor(tcn), CURRICULUM[0][1])
    env = VecMonitor(SubprocVecEnv([make] * n_envs))
    env = VecNormalize(env, norm_obs=False, gamma=0.98)  # scales the reward only
    torch.set_num_threads(1)
    model = PPO(
        "MlpPolicy", env, seed=seed, device="cpu", verbose=1,
        n_steps=960, batch_size=240, n_epochs=8, gamma=0.98, gae_lambda=0.95,
        learning_rate=2e-4, target_kl=0.015, policy_kwargs={"net_arch": [64, 64], "log_std_init": -1.2},
    )
    print(f"[imitation] loss {imitate(model, env):.4f}", flush=True)
    model.learn(steps, callback=Curriculum())
    env.close()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tcn", type=Path, default=DEFAULT_TCN)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    print("saved", train(a.tcn, a.out, a.steps, seed=a.seed))
