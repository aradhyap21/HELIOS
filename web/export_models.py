"""Write web/models.js from the trained network and controller.

Run from the repository root:  python -m web.export_models
"""

import base64
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from stft.streaming import _HALF_TAPS
from tcn.checkpoint import load_checkpoint

LAYERS = {"a": "mlp_extractor.policy_net.0", "b": "mlp_extractor.policy_net.2", "o": "action_net"}


def pack(items):
    shapes, raw = [], b""
    for name, value in items:
        value = np.asarray(value, np.float32)
        shapes.append([name, list(value.shape)])
        raw += value.astype("<f2").tobytes()
    return {"shapes": shapes, "data": base64.b64encode(raw).decode()}


def main():
    model, calibration = load_checkpoint("models/tcn_sim.pt")
    net = model.state_dict()
    policy = PPO.load("models/ppo_controller.zip", device="cpu").policy.state_dict()
    out = {
        "net": pack((k, v.numpy()) for k, v in net.items() if not k.startswith("feature_")),
        "policy": pack(
            (f"{short}.{part[0]}", policy[f"{name}.{part}"].numpy())
            for short, name in LAYERS.items()
            for part in ("weight", "bias")
        ),
        "mean": net["feature_mean"].tolist(),
        "std": net["feature_std"].tolist(),
        "scale": calibration.scale,
        "bias": calibration.bias,
        "taps": _HALF_TAPS.tolist(),
    }
    header = "// Generated from models/tcn_sim.pt and models/ppo_controller.zip by web/export_models.py.\n"
    path = Path(__file__).with_name("models.js")
    path.write_text(header + "export default " + json.dumps(out, separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    main()
