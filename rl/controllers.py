"""Controllers: ``observation dict -> (delta mixture ratio, delta phase)``."""

from __future__ import annotations

from rl.env import to_command, to_observation
from rl.safety import MAX_DELTA_MR


def no_control(_: dict) -> tuple[float, float]:
    return 0.0, 0.0


def rule(o: dict) -> tuple[float, float]:
    """Simple baseline: when alarmed, move away from the most unstable mixture."""
    if o["instability_prob"] < 0.5:
        return o["delta_mixture_ratio"], 0.0  # hold what is applied
    return (MAX_DELTA_MR if o["mixture_ratio"] > 2.6 else -MAX_DELTA_MR), 0.0


def policy(path):
    """The trained PPO policy, deterministic."""
    from stable_baselines3 import PPO

    model = PPO.load(path, device="cpu")
    return lambda o: to_command(model.predict(to_observation(o), deterministic=True)[0])
