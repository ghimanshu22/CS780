"""Submission template.

Edit `policy()` to generate actions from an observation.
The evaluator will import this file and call `policy(obs, rng)`.

Action space (strings): 'L45', 'L22', 'FW', 'R22', 'R45'
Observation: numpy array shape (18,), values are 0/1.
"""

from typing import Sequence

import numpy as np

ACTIONS: Sequence[str] = ("L45", "L22", "FW", "R22", "R45")

Q = np.load("Q_values.npy")


def obs_to_state(obs):
    return int("".join(obs.astype(int).astype(str)), 2)

def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    """Return one action for the current observation."""
    # Baseline: biased random walk that mostly goes forward.
    # Replace with your own logic.
    state = obs_to_state(obs)
    action = np.argmax([Q[state]])
    return ACTIONS[action]










from typing import Sequence
import numpy as np
import torch

from model import D3QN

ACTIONS: Sequence[str] = ("L45", "L22", "FW", "R22", "R45")

# load model
model = D3QN()
model.load_state_dict(torch.load("d3qn_weights.pth", map_location="cpu"))
model.eval()

def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        q_values = model(obs_tensor)

    action = torch.argmax(q_values).item()
    return ACTIONS[action]