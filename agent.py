
import os
import numpy as np


VALID_MOVES = ["L45", "L22", "FW", "R22", "R45"]

class Memory:
    
    
    def __init__(self, memory_depth=4, feature_width=18):
        self.depth = memory_depth
        self.width = feature_width
        self._history_matrix = np.zeros((memory_depth, feature_width), dtype=np.float32)
        self._is_primed = False

    def flat(self, current_observation):
        flat_obs = np.asarray(current_observation, dtype=np.float32).flatten()
        
        if not self._is_primed:
            self._history_matrix[:] = flat_obs
            self._is_primed = True
        else:
            self._history_matrix[:-1] = self._history_matrix[1:]
            self._history_matrix[-1] = flat_obs
            
        return self._history_matrix.flatten()


class EvaluationEngine:
    
    def __init__(self):
        self.memory = Memory(memory_depth=4, feature_width=18)
        self.model_ready = False
        self.brain = None
        self.torch_lib = None
        
    def initialize(self):
        try:
            import torch
            import torch.nn as nn
            self.torch_lib = torch
            
            class DuelingNet(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.feature = nn.Sequential(
                        nn.Linear(72, 256),
                        nn.ReLU(),
                        nn.Linear(256, 128),
                        nn.ReLU()
                    )
                    self.value_stream = nn.Sequential(
                        nn.Linear(128, 64),
                        nn.ReLU(),
                        nn.Linear(64, 1)
                    )
                    self.advantage_stream = nn.Sequential(
                        nn.Linear(128, 64),
                        nn.ReLU(),
                        nn.Linear(64, 5)
                    )

                def forward(self, state_in):
                    feat = self.feature(state_in)
                    val = self.value_stream(feat)
                    adv = self.advantage_stream(feat)
                    return val + (adv - adv.mean(dim=1, keepdim=True))

            self.brain = DuelingNet()
            
            target_file = os.path.join(os.path.dirname(__file__), "weights.pth")
            if os.path.exists(target_file):
                payload = torch.load(target_file, map_location="cpu")
                
                extracted_state = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
                self.brain.load_state_dict(extracted_state)
                
            self.brain.eval()
            self.model_ready = True
            
        except Exception:
            self.model_ready = False

    def heuristic_action(self, obs, rng):

        robot_is_stuck = (len(obs) >= 18 and obs[17] == 1)
        
        if robot_is_stuck:
            distribution = [0.25, 0.25, 0.0, 0.25, 0.25]
        else:
            distribution = [0.05, 0.10, 0.70, 0.10, 0.05]
            
        decision = rng.choice(5, p=distribution)
        return VALID_MOVES[decision]

    def predict(self, obs, rng):
        """Main inference pipeline."""
        if not self.model_ready:
            return self.heuristic_action(obs, rng)

        context_vector = self.memory.flat(obs)
        tensor_input = self.torch_lib.FloatTensor(context_vector).unsqueeze(0)
        
        with self.torch_lib.no_grad():
            action_scores = self.brain(tensor_input)
            best_idx = int(self.torch_lib.argmax(action_scores, dim=1).item())
            
        return VALID_MOVES[best_idx]

_EVALUATOR = None

def policy(obs, rng=None):
    global _EVALUATOR
    
    if rng is None:
        rng = np.random.default_rng()
        
    if _EVALUATOR is None:
        _EVALUATOR = EvaluationEngine()
        _EVALUATOR.initialize()
        
    return _EVALUATOR.predict(obs, rng)