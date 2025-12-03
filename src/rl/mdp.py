"""
Markov Decision Process formulation for code-switched speech synthesis.
Version 3.4 December 2024
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass


@dataclass
class MDPConfig:
    """MDP configuration."""
    state_dim: int = 1536
    action_dim: int = 100000
    max_episode_length: int = 50
    vocab_size: int = 50000
    languages: List[str] = None

    def __post_init__(self):
        if self.languages is None:
            self.languages = ["Hindi", "Marathi"]


class CodeSwitchedMDP:
    """
    Markov Decision Process for code-switched speech synthesis.

    State space:
        - Prefix embeddings (768-dim): XLM-RoBERTa contextualized embeddings
        - Language encoding (2-dim): One-hot for current language
        - Linguistic features (256-dim): POS tags, dependencies, morphology
        - Phonetic features (256-dim): BiLSTM over phoneme sequences
        - Positional features (254-dim): Position, boundaries, progress

    Action space:
        - Factorized: (language_choice, word_selection)
        - Language: 2 choices (Hindi/Marathi)
        - Word: 50,000 BPE tokens
    """

    def __init__(self, config: MDPConfig):
        self.config = config
        self.state_dim = config.state_dim
        self.action_dim = config.action_dim
        self.max_episode_length = config.max_episode_length
        self.vocab_size = config.vocab_size
        self.num_languages = len(config.languages)

    def get_state_shape(self) -> int:
        """Return state dimensionality."""
        return self.state_dim

    def get_action_shape(self) -> Tuple[int, int]:
        """Return action space shape (num_languages, vocab_size)."""
        return (self.num_languages, self.vocab_size)

    def is_terminal(self, step: int, last_token: int = None) -> bool:
        """Check if episode is terminal."""
        if step >= self.max_episode_length:
            return True
        if last_token is not None and last_token == 0:  # EOS token
            return True
        return False


class StateBuilder:
    """Builds state representations for the MDP."""

    def __init__(self, config: MDPConfig, device: str = "cpu"):
        self.config = config
        self.device = device

    def build_state(
        self,
        prefix_embedding: torch.Tensor,  # (768,)
        current_language: int,  # 0 or 1
        linguistic_features: torch.Tensor,  # (256,)
        phonetic_features: torch.Tensor,  # (256,)
        positional_features: torch.Tensor,  # (254,)
    ) -> torch.Tensor:
        """
        Build complete state from components.

        Args:
            prefix_embedding: Contextualized embeddings of prefix
            current_language: Current language index (0=Hindi, 1=Marathi)
            linguistic_features: POS, dependency, morphological features
            phonetic_features: Phonetic encodings
            positional_features: Position information

        Returns:
            State vector of shape (1536,)
        """
        # Language one-hot encoding
        language_encoding = torch.zeros(2, device=self.device)
        language_encoding[current_language] = 1.0

        # Concatenate all components
        state = torch.cat([
            prefix_embedding.to(self.device),
            language_encoding,
            linguistic_features.to(self.device),
            phonetic_features.to(self.device),
            positional_features.to(self.device),
        ])

        assert state.shape[0] == self.config.state_dim, \
            f"State dimension mismatch: {state.shape[0]} != {self.config.state_dim}"

        return state

    def get_prefix_embedding_indices(self) -> slice:
        """Get indices for prefix embeddings in state."""
        return slice(0, 768)

    def get_language_encoding_indices(self) -> slice:
        """Get indices for language encoding in state."""
        return slice(768, 770)

    def get_linguistic_features_indices(self) -> slice:
        """Get indices for linguistic features in state."""
        return slice(770, 1026)

    def get_phonetic_features_indices(self) -> slice:
        """Get indices for phonetic features in state."""
        return slice(1026, 1282)

    def get_positional_features_indices(self) -> slice:
        """Get indices for positional features in state."""
        return slice(1282, 1536)


class ActionSpace:
    """Factorized action space for code-switched speech synthesis."""

    def __init__(self, num_languages: int = 2, vocab_size: int = 50000):
        self.num_languages = num_languages
        self.vocab_size = vocab_size
        self.action_dim = num_languages * vocab_size

    def encode_action(self, language_id: int, token_id: int) -> int:
        """Encode factorized action to flat action index."""
        assert 0 <= language_id < self.num_languages
        assert 0 <= token_id < self.vocab_size
        return language_id * self.vocab_size + token_id

    def decode_action(self, action_id: int) -> Tuple[int, int]:
        """Decode flat action index to factorized action."""
        assert 0 <= action_id < self.action_dim
        language_id = action_id // self.vocab_size
        token_id = action_id % self.vocab_size
        return language_id, token_id

    def sample_language(self) -> int:
        """Sample language uniformly."""
        return np.random.randint(0, self.num_languages)

    def sample_token(self) -> int:
        """Sample token uniformly."""
        return np.random.randint(0, self.vocab_size)

    def sample_action(self) -> int:
        """Sample action uniformly from full action space."""
        return np.random.randint(0, self.action_dim)


class Trajectory:
    """Stores a trajectory (episode) in the MDP."""

    def __init__(self):
        self.states: List[torch.Tensor] = []
        self.actions: List[int] = []
        self.rewards: List[float] = []
        self.next_states: List[torch.Tensor] = []
        self.dones: List[bool] = []
        self.log_probs: List[float] = []

    def add_transition(
        self,
        state: torch.Tensor,
        action: int,
        reward: float,
        next_state: torch.Tensor,
        done: bool,
        log_prob: float = None,
    ):
        """Add transition to trajectory."""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.next_states.append(next_state)
        self.dones.append(done)
        if log_prob is not None:
            self.log_probs.append(log_prob)

    def get_cumulative_reward(self, gamma: float = 1.0) -> float:
        """Get cumulative discounted reward."""
        cumulative = 0.0
        discount = 1.0
        for reward in self.rewards:
            cumulative += discount * reward
            discount *= gamma
        return cumulative

    def length(self) -> int:
        """Get trajectory length."""
        return len(self.states)

    def to_tensors(self, device: str = "cpu"):
        """Convert to tensors."""
        return {
            "states": torch.stack(self.states).to(device),
            "actions": torch.tensor(self.actions, dtype=torch.long).to(device),
            "rewards": torch.tensor(self.rewards, dtype=torch.float32).to(device),
            "next_states": torch.stack(self.next_states).to(device),
            "dones": torch.tensor(self.dones, dtype=torch.bool).to(device),
        }
