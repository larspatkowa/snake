from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from model import ConvQNet, LinearQNet


@dataclass
class Experience:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class DQNAgent:
    def __init__(
        self,
        input_size: int = 17,
        hidden_size: int = 256,
        output_size: int = 3,
        lr: float = 0.001,
        gamma: float = 0.9,
        max_memory: int = 100_000,
        batch_size: int = 512,
        tau: float = 0.01,
        use_double: bool = True,
        use_conv: bool = False,
        input_shape: tuple[int, int, int] | None = None,
        device: torch.device | str | None = None,
        seed: int | None = None,
    ) -> None:
        self.gamma = gamma
        self.batch_size = batch_size
        self.tau = tau
        self.use_double = use_double
        self.random = random.Random(seed)

        if device is None:
            self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if use_conv:
            if input_shape is None:
                raise ValueError("input_shape is required when use_conv is True")
            self.model = ConvQNet(input_shape, hidden_size, output_size)
            self.target_model = ConvQNet(input_shape, hidden_size, output_size)
        else:
            self.model = LinearQNet(input_size, hidden_size, output_size)
            self.target_model = LinearQNet(input_size, hidden_size, output_size)
        self.model.to(self.device)
        self.target_model.to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()

        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.SmoothL1Loss()
        self.memory: Deque[Experience] = deque(maxlen=max_memory)

    def remember(self, experience: Experience) -> None:
        self.memory.append(experience)

    def train_long_memory(self) -> None:
        if len(self.memory) < self.batch_size:
            mini_sample = list(self.memory)
        else:
            mini_sample = self.random.sample(self.memory, self.batch_size)

        states = [experience.state for experience in mini_sample]
        actions = [experience.action for experience in mini_sample]
        rewards = [experience.reward for experience in mini_sample]
        next_states = [experience.next_state for experience in mini_sample]
        dones = [experience.done for experience in mini_sample]
        self._train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self._train_step([state], [action], [reward], [next_state], [done])

    def _train_step(
        self,
        states: List[np.ndarray],
        actions: List[int],
        rewards: List[float],
        next_states: List[np.ndarray],
        dones: List[bool],
    ) -> None:
        state_tensor = torch.tensor(np.array(states), dtype=torch.float32, device=self.device)
        next_state_tensor = torch.tensor(np.array(next_states), dtype=torch.float32, device=self.device)
        action_tensor = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        reward_tensor = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        done_tensor = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        q_pred = self.model(state_tensor).gather(1, action_tensor)

        with torch.no_grad():
            if self.use_double:
                next_actions = self.model(next_state_tensor).argmax(dim=1, keepdim=True)
                next_q = self.target_model(next_state_tensor).gather(1, next_actions)
            else:
                next_q = self.target_model(next_state_tensor).max(dim=1, keepdim=True).values

            q_target = reward_tensor + (1.0 - done_tensor) * self.gamma * next_q

        self.optimizer.zero_grad()
        loss = self.criterion(q_pred, q_target)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
        self.optimizer.step()
        self.soft_update_target()

    def soft_update_target(self) -> None:
        for target_param, param in zip(self.target_model.parameters(), self.model.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

    def get_action(self, state: np.ndarray, epsilon: float) -> int:
        if self.random.random() < epsilon:
            return self.random.randint(0, 2)

        q_values = self.get_q_values(state)
        return int(np.argmax(q_values))

    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device)
        if state_tensor.dim() == 3:
            state_tensor = state_tensor.unsqueeze(0)
        with torch.no_grad():
            prediction = self.model(state_tensor)
        return prediction.squeeze(0).detach().cpu().numpy()