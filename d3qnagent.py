from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import DuelingQNetwork

@dataclass
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class ObservationStacker:
    def __init__(self, n_stack: int = 4, obs_dim: int = 18) -> None:
        self.n_stack = n_stack
        self.obs_dim = obs_dim
       
        self.frames = np.zeros((n_stack, obs_dim), dtype=np.float32)

    @property
    def stacked_dim(self) -> int:
        return self.n_stack * self.obs_dim

    def reset(self, obs: np.ndarray) -> np.ndarray:
        obs_flat = np.asarray(obs, dtype=np.float32).ravel()
        for i in range(self.n_stack):
            self.frames[i] = obs_flat
        return self.frames.ravel()

    def push(self, obs: np.ndarray) -> np.ndarray:
        # Shift rows up by 1, replace bottom row. Much faster than deque.
        self.frames = np.roll(self.frames, shift=-1, axis=0)
        self.frames[-1] = np.asarray(obs, dtype=np.float32).ravel()
        return self.frames.ravel()


class SumTree:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.data = np.zeros(capacity, dtype=object)
        self.write = 0
        self.n_entries = 0

    def total(self) -> float:
        return self.tree[0]

    def add(self, p: float, data):
        idx = self.write + self.capacity - 1
        self.data[self.write] = data
        self.update(idx, p)
        self.write = (self.write + 1) % self.capacity
        if self.n_entries < self.capacity:
            self.n_entries += 1

    def update(self, idx: int, p: float):
        change = p - self.tree[idx]
        self.tree[idx] = p
        while idx > 0:
            idx = (idx - 1) // 2
            self.tree[idx] += change

    def get(self, s: float):
        idx = 0
        while True:
            left = 2 * idx + 1
            right = left + 1
            if left >= len(self.tree):
                break
            if s <= self.tree[left]:
                idx = left
            else:
                s -= self.tree[left]
                idx = right
        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[data_idx]

class PrioritizedReplayBuffer:
    def __init__(self, capacity: int, alpha: float = 0.6) -> None:
        self.capacity = int(capacity)
        self.alpha = float(alpha)
        self.tree = SumTree(self.capacity)
        self.max_priority = 1.0

    def __len__(self) -> int:
        return self.tree.n_entries

    def push(self, transition: Transition) -> None:
        priority = self.max_priority
        self.tree.add(priority, transition)

    def sample(self, batch_size: int, beta: float):
        states, actions, rewards, next_states, dones = [], [], [], [], []
        indices, weights = [], []
        
        segment = self.tree.total() / batch_size
        
        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = random.uniform(a, b)
            
            idx, p, data = self.tree.get(s)
            
            if data is None: continue # Safety
            
            states.append(data.state)
            actions.append(data.action)
            rewards.append(data.reward)
            next_states.append(data.next_state)
            dones.append(data.done)
            indices.append(idx)
            
            prob = p / self.tree.total()
            weight = (self.tree.n_entries * prob) ** (-beta)
            weights.append(weight)
            
        weights = np.array(weights, dtype=np.float32)
        weights /= weights.max()
        
        return (np.stack(states), np.array(actions, dtype=np.int64), 
                np.array(rewards, dtype=np.float32), np.stack(next_states), 
                np.array(dones, dtype=np.float32), np.array(indices), weights)

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        for idx, priority in zip(indices, priorities):
            p = float(max(priority, 1e-6)) ** self.alpha
            self.max_priority = max(self.max_priority, p)
            self.tree.update(int(idx), p)

class D3QNAgent:
    EXPLORE_PROBS = np.array([0.05, 0.15, 0.60, 0.15, 0.05], dtype=np.float64)
    STUCK_PROBS = np.array([0.25, 0.25, 0.0, 0.25, 0.25], dtype=np.float64)

    def __init__(
        self,
        state_dim: int = 18,
        action_dim: int = 5,
        hidden_dims: tuple[int, int] = (256, 128),
        lr: float = 1e-4,
        gamma: float = 0.99,
        buffer_capacity: int = 50_000,
        batch_size: int = 64,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: int = 200_000,
        tau: float = 0.005,
        per_alpha: float = 0.6,
        per_beta_start: float = 0.4,
        per_beta_frames: int = 200_000,
        per_eps: float = 1e-5,
        n_step: int = 3,
        device: Optional[str] = None,
    ) -> None:
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)

        self.epsilon_start = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        self.epsilon_decay = int(max(1, epsilon_decay))
        self.epsilon = float(epsilon_start)

        self.tau = float(tau)

        self.per_beta_start = float(per_beta_start)
        self.per_beta_frames = int(max(1, per_beta_frames))
        self.per_eps = float(per_eps)

        self.n_step = int(max(1, n_step))
        self.n_step_buffer: Deque[Tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=self.n_step)

        if device is not None:
            selected_device = device
        elif torch.cuda.is_available():
            selected_device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            selected_device = "mps"
        else:
            selected_device = "cpu"
        self.device = torch.device(selected_device)

        self.policy_net = DuelingQNetwork(
            input_dim=self.state_dim,
            output_dim=self.action_dim,
            hidden_dims=hidden_dims,
        ).to(self.device)
        self.target_net = DuelingQNetwork(
            input_dim=self.state_dim,
            output_dim=self.action_dim,
            hidden_dims=hidden_dims,
        ).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)
        self.memory = PrioritizedReplayBuffer(capacity=buffer_capacity, alpha=per_alpha)

        self.steps_done = 0
        self.learn_steps = 0

    def _compute_epsilon(self) -> float:
        ratio = min(1.0, self.steps_done / float(self.epsilon_decay))
        return self.epsilon_start + ratio * (self.epsilon_end - self.epsilon_start)

    def _compute_beta(self) -> float:
        ratio = min(1.0, self.learn_steps / float(self.per_beta_frames))
        return self.per_beta_start + ratio * (1.0 - self.per_beta_start)

    def select_action(
        self,
        state: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        explore: bool = True,
        inference_epsilon: float = 0.0,
    ) -> int:
        generator = rng if rng is not None else np.random.default_rng()
        self.epsilon = self._compute_epsilon()
        eps = self.epsilon if explore else float(max(0.0, inference_epsilon))
        self.steps_done += 1

        if generator.random() < eps:
            is_stuck = (state is not None and len(state) >= 18 and state[-1] == 1)
            probs = self.STUCK_PROBS if is_stuck else self.EXPLORE_PROBS
            return int(generator.choice(self.action_dim, p=probs))

        state_tensor = torch.from_numpy(np.asarray(state, dtype=np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return int(self.policy_net(state_tensor).argmax(dim=1).item())

    def _compute_n_step_transition(self) -> Optional[Transition]:
        if len(self.n_step_buffer) < self.n_step:
            return None

        reward_sum = 0.0
        next_state = self.n_step_buffer[-1][3]
        done = self.n_step_buffer[-1][4]

        for idx, (_, _, r, ns, d) in enumerate(self.n_step_buffer):
            reward_sum += (self.gamma ** idx) * float(r)
            next_state = ns
            if d:
                done = True
                break

        state, action, _, _, _ = self.n_step_buffer[0]
        return Transition(
            state=np.array(state, dtype=np.float32, copy=True),
            action=int(action),
            reward=float(reward_sum),
            next_state=np.array(next_state, dtype=np.float32, copy=True),
            done=bool(done),
        )

    def _flush_n_step_on_done(self) -> None:
        while self.n_step_buffer:
            transition = self._compute_n_step_transition()
            if transition is not None:
                self.memory.push(transition)
            self.n_step_buffer.popleft()

    def step(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> Optional[float]:
        if self.n_step == 1:
            transition = Transition(
                state=np.array(state, dtype=np.float32, copy=True),
                action=int(action),
                reward=float(reward),
                next_state=np.array(next_state, dtype=np.float32, copy=True),
                done=bool(done),
            )
            self.memory.push(transition)
        else:
            self.n_step_buffer.append((
                np.array(state, dtype=np.float32, copy=True),
                int(action),
                float(reward),
                np.array(next_state, dtype=np.float32, copy=True),
                bool(done),
            ))
            transition = self._compute_n_step_transition()
            if transition is not None:
                self.memory.push(transition)
                self.n_step_buffer.popleft()
            if done:
                self._flush_n_step_on_done()

        if len(self.memory) >= self.batch_size:
            return self.learn()

        return None

    def learn(self) -> Optional[float]:
        if len(self.memory) < self.batch_size:
            return None

        beta = self._compute_beta()
        states, actions, rewards, next_states, dones, indices, weights = self.memory.sample(
            self.batch_size, beta=beta
        )

        states_t = torch.from_numpy(states).to(self.device)
        actions_t = torch.from_numpy(actions).to(self.device)
        rewards_t = torch.from_numpy(rewards).to(self.device)
        next_states_t = torch.from_numpy(next_states).to(self.device)
        dones_t = torch.from_numpy(dones).to(self.device)
        weights_t = torch.from_numpy(weights).to(self.device)

        q_values = self.policy_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        gamma_n = self.gamma ** self.n_step
        with torch.no_grad():
            next_actions = self.policy_net(next_states_t).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_states_t).gather(1, next_actions).squeeze(1)
            targets = rewards_t + (1.0 - dones_t) * gamma_n * next_q

        td_errors = targets - q_values
        losses = F.smooth_l1_loss(q_values, targets, reduction="none")
        loss = (weights_t * losses).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        new_priorities = td_errors.detach().abs().cpu().numpy() + self.per_eps
        self.memory.update_priorities(indices=indices, priorities=new_priorities)

        self.learn_steps += 1
        self._soft_update_target_network()

        return float(loss.item())

    # IMPROVED: Soft Update method
    def _soft_update_target_network(self) -> None:
        for target_param, policy_param in zip(self.target_net.parameters(), self.policy_net.parameters()):
            target_param.data.copy_(self.tau * policy_param.data + (1.0 - self.tau) * target_param.data)

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.policy_net.state_dict(),
                "target_state_dict": self.target_net.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "steps_done": self.steps_done,
                "learn_steps": self.learn_steps,
            },
            path,
        )

    def load(self, path: Union[str, Path], map_location: str = "cpu") -> None:
        checkpoint = torch.load(Path(path), map_location=map_location)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            self.policy_net.load_state_dict(checkpoint["model_state_dict"])
            self.target_net.load_state_dict(
                checkpoint.get("target_state_dict", checkpoint["model_state_dict"])
            )
            optimizer_state = checkpoint.get("optimizer_state_dict")
            if optimizer_state is not None:
                self.optimizer.load_state_dict(optimizer_state)
            self.epsilon = float(checkpoint.get("epsilon", self.epsilon))
            self.steps_done = int(checkpoint.get("steps_done", self.steps_done))
            self.learn_steps = int(checkpoint.get("learn_steps", self.learn_steps))
        else:
            self.policy_net.load_state_dict(checkpoint)
            self.target_net.load_state_dict(self.policy_net.state_dict())

        self.policy_net.to(self.device)
        self.target_net.to(self.device)
        self.target_net.eval()