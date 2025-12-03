"""
Reinforcement Learning Agents: PPO, DQN, SARSA.
Version 3.4 December 2024
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass
from collections import defaultdict
import logging

from .policy_network import (
    FactorizedPolicyNetwork,
    ValueNetwork,
    PolicyNetworkConfig,
)
from .mdp import Trajectory


logger = logging.getLogger(__name__)


@dataclass
class PPOConfig:
    """PPO Configuration."""
    learning_rate: float = 3e-4
    batch_size: int = 256
    num_epochs: int = 100
    mini_batches_per_epoch: int = 4
    epsilon_clip: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    gamma: float = 1.0
    gae_lambda: float = 0.95
    device: str = "cpu"


class PPOAgent:
    """Proximal Policy Optimization Agent."""

    def __init__(
        self,
        policy_config: PolicyNetworkConfig,
        ppo_config: PPOConfig,
    ):
        self.policy_config = policy_config
        self.ppo_config = ppo_config
        self.device = ppo_config.device

        # Networks
        self.policy_network = FactorizedPolicyNetwork(policy_config).to(self.device)
        self.value_network = ValueNetwork(policy_config).to(self.device)

        # Optimizers
        self.policy_optimizer = optim.Adam(
            self.policy_network.parameters(),
            lr=ppo_config.learning_rate,
        )
        self.value_optimizer = optim.Adam(
            self.value_network.parameters(),
            lr=ppo_config.learning_rate,
        )

        # Learning rate scheduler
        self.policy_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.policy_optimizer,
            T_max=ppo_config.num_epochs,
        )
        self.value_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.value_scheduler,
            T_max=ppo_config.num_epochs,
        )

    def select_action(self, state: torch.Tensor) -> Tuple[int, int, float]:
        """
        Select action using current policy.

        Args:
            state: (state_dim,)

        Returns:
            language_id: Language index
            token_id: Token index
            log_prob: Log probability of action
        """
        with torch.no_grad():
            state = state.unsqueeze(0).to(self.device)
            language_id, token_id, log_prob = self.policy_network.sample_action(state)

        return language_id, token_id, log_prob.item()

    def compute_gae(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        next_values: torch.Tensor,
        dones: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Generalized Advantage Estimation (GAE).

        Args:
            rewards: (episode_length,)
            values: (episode_length,)
            next_values: (episode_length,)
            dones: (episode_length,)

        Returns:
            advantages: (episode_length,)
            returns: (episode_length,)
        """
        episode_length = len(rewards)
        advantages = torch.zeros(episode_length, device=self.device)
        gae = 0.0

        for t in reversed(range(episode_length)):
            if t == episode_length - 1:
                next_value = next_values[t]
            else:
                next_value = values[t + 1]

            delta = rewards[t] + self.ppo_config.gamma * next_value * (1 - dones[t]) - values[t]
            gae = delta + self.ppo_config.gamma * self.ppo_config.gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae

        returns = advantages + values
        return advantages, returns

    def train_epoch(
        self,
        trajectories: List[Trajectory],
    ) -> Dict[str, float]:
        """
        Train for one epoch on collected trajectories.

        Args:
            trajectories: List of trajectories

        Returns:
            metrics: Dictionary of training metrics
        """
        # Collect all transitions
        all_states = []
        all_actions = []
        all_rewards = []
        all_dones = []

        for traj in trajectories:
            traj_tensors = traj.to_tensors(self.device)
            all_states.append(traj_tensors["states"])
            all_actions.append(traj_tensors["actions"])
            all_rewards.append(traj_tensors["rewards"])
            all_dones.append(traj_tensors["dones"])

        # Concatenate all trajectories
        all_states = torch.cat(all_states, dim=0)  # (total_transitions, state_dim)
        all_actions = torch.cat(all_actions, dim=0)  # (total_transitions,)
        all_rewards = torch.cat(all_rewards, dim=0)  # (total_transitions,)
        all_dones = torch.cat(all_dones, dim=0)  # (total_transitions,)

        # Compute values and advantages
        with torch.no_grad():
            values = self.value_network(all_states)
            next_values = self.value_network(all_states)  # Simplified; would need actual next states

        advantages, returns = self.compute_gae(all_rewards, values, next_values, all_dones)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Training metrics
        metrics = defaultdict(list)

        # Mini-batch training
        num_transitions = len(all_states)
        mini_batch_size = max(1, num_transitions // self.ppo_config.mini_batches_per_epoch)

        for epoch in range(self.ppo_config.num_epochs):
            # Shuffle indices
            indices = torch.randperm(num_transitions, device=self.device)

            for start_idx in range(0, num_transitions, mini_batch_size):
                end_idx = min(start_idx + mini_batch_size, num_transitions)
                batch_indices = indices[start_idx:end_idx]

                batch_states = all_states[batch_indices]
                batch_actions = all_actions[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]

                # Decode actions
                batch_lang_actions = batch_actions // self.policy_config.vocab_size
                batch_token_actions = batch_actions % self.policy_config.vocab_size

                # Policy loss
                new_log_probs = self.policy_network.get_action_log_probs(
                    batch_states, batch_lang_actions, batch_token_actions
                )

                with torch.no_grad():
                    old_log_probs = new_log_probs.clone()

                ratio = torch.exp(new_log_probs - old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(
                    ratio,
                    1 - self.ppo_config.epsilon_clip,
                    1 + self.ppo_config.epsilon_clip,
                ) * batch_advantages

                policy_loss = -torch.min(surr1, surr2).mean()

                # Entropy bonus
                entropy_loss = -self.ppo_config.entropy_coefficient * 0.01

                # Total policy loss
                total_policy_loss = policy_loss + entropy_loss

                # Update policy network
                self.policy_optimizer.zero_grad()
                total_policy_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy_network.parameters(), max_norm=0.5)
                self.policy_optimizer.step()

                # Value loss
                new_values = self.value_network(batch_states)
                value_loss = nn.MSELoss()(new_values, batch_returns)

                # Update value network
                self.value_optimizer.zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.value_network.parameters(), max_norm=0.5)
                self.value_optimizer.step()

                metrics["policy_loss"].append(policy_loss.item())
                metrics["value_loss"].append(value_loss.item())
                metrics["entropy_loss"].append(entropy_loss.item())

        # Update learning rates
        self.policy_scheduler.step()
        self.value_scheduler.step()

        # Average metrics
        return {
            "policy_loss": np.mean(metrics["policy_loss"]),
            "value_loss": np.mean(metrics["value_loss"]),
            "entropy_loss": np.mean(metrics["entropy_loss"]),
        }

    def save_checkpoint(self, path: str):
        """Save agent checkpoint."""
        torch.save({
            "policy_state_dict": self.policy_network.state_dict(),
            "value_state_dict": self.value_network.state_dict(),
            "policy_optimizer": self.policy_optimizer.state_dict(),
            "value_optimizer": self.value_optimizer.state_dict(),
        }, path)
        logger.info(f"Saved checkpoint to {path}")

    def load_checkpoint(self, path: str):
        """Load agent checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_network.load_state_dict(checkpoint["policy_state_dict"])
        self.value_network.load_state_dict(checkpoint["value_state_dict"])
        self.policy_optimizer.load_state_dict(checkpoint["policy_optimizer"])
        self.value_optimizer.load_state_dict(checkpoint["value_optimizer"])
        logger.info(f"Loaded checkpoint from {path}")


class DQNAgent:
    """Deep Q-Network Agent."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        device: str = "cpu",
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.device = device

        # Q-networks
        self.q_network = nn.Sequential(
            nn.Linear(state_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, action_dim),
        ).to(device)

        self.target_q_network = nn.Sequential(
            nn.Linear(state_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, action_dim),
        ).to(device)

        self.target_q_network.load_state_dict(self.q_network.state_dict())

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)

    def select_action(self, state: torch.Tensor, epsilon: float = 0.0) -> int:
        """Select action using epsilon-greedy strategy."""
        if np.random.random() < epsilon:
            return np.random.randint(0, self.action_dim)

        with torch.no_grad():
            q_values = self.q_network(state.unsqueeze(0).to(self.device))
            return int(q_values.argmax(dim=-1).item())

    def update(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        dones: torch.Tensor,
    ) -> float:
        """Update Q-network."""
        q_values = self.q_network(states)
        q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_values = self.target_q_network(next_states).max(dim=1)[0]
            target_q_values = rewards + self.gamma * next_q_values * (~dones)

        loss = nn.MSELoss()(q_values, target_q_values)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()

        return loss.item()

    def update_target_network(self, tau: float = 0.001):
        """Soft update target network."""
        for target_param, param in zip(self.target_q_network.parameters(), self.q_network.parameters()):
            target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)


class SARSAAgent:
    """SARSA (on-policy TD) Agent."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        learning_rate: float = 1e-3,
        epsilon: float = 0.1,
        gamma: float = 0.99,
        device: str = "cpu",
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        self.gamma = gamma
        self.device = device

        self.q_network = nn.Sequential(
            nn.Linear(state_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, action_dim),
        ).to(device)

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)

    def select_action(self, state: torch.Tensor) -> int:
        """Select action using epsilon-greedy strategy."""
        if np.random.random() < self.epsilon:
            return np.random.randint(0, self.action_dim)

        with torch.no_grad():
            q_values = self.q_network(state.unsqueeze(0).to(self.device))
            return int(q_values.argmax(dim=-1).item())

    def update(
        self,
        state: torch.Tensor,
        action: int,
        reward: float,
        next_state: torch.Tensor,
        next_action: int,
        done: bool,
    ) -> float:
        """Update Q-network using SARSA update rule."""
        q_value = self.q_network(state.unsqueeze(0).to(self.device))[0, action]

        with torch.no_grad():
            next_q_value = self.q_network(next_state.unsqueeze(0).to(self.device))[0, next_action]
            target_q_value = reward + self.gamma * next_q_value * (not done)

        loss = nn.MSELoss()(q_value, target_q_value)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()
