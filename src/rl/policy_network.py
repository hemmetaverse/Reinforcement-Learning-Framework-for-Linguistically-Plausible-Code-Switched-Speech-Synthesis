"""
Factorized policy network for code-switched speech synthesis.
Version 3.4 December 2024
"""

import torch
import torch.nn as nn
from typing import Tuple, Dict, Optional
from dataclasses import dataclass


@dataclass
class PolicyNetworkConfig:
    """Policy network configuration."""
    state_dim: int = 1536
    vocab_size: int = 50000
    num_languages: int = 2
    hidden_dim: int = 512
    encoder_layers: int = 3
    token_decoder_layers: int = 6
    num_heads: int = 8
    dropout: float = 0.1


class StateEncoder(nn.Module):
    """Encodes state representation."""

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        layers = []
        prev_dim = input_dim

        for i in range(num_layers):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            layers.append(nn.LayerNorm(hidden_dim))
            prev_dim = hidden_dim

        self.network = nn.Sequential(*layers)
        self.output_dim = hidden_dim

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            state: (batch_size, state_dim)
        Returns:
            encoded: (batch_size, hidden_dim)
        """
        return self.network(state)


class LanguageHead(nn.Module):
    """Predicts language choice."""

    def __init__(self, input_dim: int, hidden_dim: int, num_languages: int, dropout: float):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_languages),
        )

    def forward(self, encoded_state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            encoded_state: (batch_size, hidden_dim)
        Returns:
            logits: (batch_size, num_languages)
        """
        return self.network(encoded_state)


class TransformerDecoder(nn.Module):
    """Transformer decoder for token prediction."""

    def __init__(self, hidden_dim: int, vocab_size: int, num_layers: int, num_heads: int, dropout: float):
        super().__init__()
        self.embedding = nn.Linear(hidden_dim, hidden_dim)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.output_projection = nn.Linear(hidden_dim, vocab_size)

    def forward(self, encoded_state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            encoded_state: (batch_size, hidden_dim)
        Returns:
            logits: (batch_size, vocab_size)
        """
        # Add sequence dimension
        x = encoded_state.unsqueeze(1)  # (batch_size, 1, hidden_dim)

        # Apply transformer decoder (self-attention)
        decoded = self.transformer_decoder(x, x)  # (batch_size, 1, hidden_dim)

        # Project to vocabulary
        logits = self.output_projection(decoded.squeeze(1))  # (batch_size, vocab_size)

        return logits


class TokenHead(nn.Module):
    """Predicts token (word) selection conditioned on language."""

    def __init__(self, input_dim: int, hidden_dim: int, vocab_size: int,
                 num_decoder_layers: int, num_heads: int, dropout: float):
        super().__init__()
        self.transformer = TransformerDecoder(
            hidden_dim=hidden_dim,
            vocab_size=vocab_size,
            num_layers=num_decoder_layers,
            num_heads=num_heads,
            dropout=dropout,
        )

    def forward(self, encoded_state: torch.Tensor, language_id: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            encoded_state: (batch_size, hidden_dim)
            language_id: (batch_size,) - optional language conditioning
        Returns:
            logits: (batch_size, vocab_size)
        """
        return self.transformer(encoded_state)


class FactorizedPolicyNetwork(nn.Module):
    """
    Factorized policy network for code-switched speech synthesis.

    Architecture:
    - Shared state encoder (3-layer MLP)
    - Language head (MLP): outputs 2 logits
    - Token head (Transformer): outputs 50k logits

    Policy: π(l, w | s) = π_L(l | s) · π_W(w | s, l)
    """

    def __init__(self, config: PolicyNetworkConfig):
        super().__init__()
        self.config = config

        # Shared encoder
        self.encoder = StateEncoder(
            input_dim=config.state_dim,
            hidden_dim=config.hidden_dim,
            num_layers=config.encoder_layers,
            dropout=config.dropout,
        )

        # Language head
        self.language_head = LanguageHead(
            input_dim=config.hidden_dim,
            hidden_dim=config.hidden_dim // 2,
            num_languages=config.num_languages,
            dropout=config.dropout,
        )

        # Token head
        self.token_head = TokenHead(
            input_dim=config.hidden_dim,
            hidden_dim=config.hidden_dim,
            vocab_size=config.vocab_size,
            num_decoder_layers=config.token_decoder_layers,
            num_heads=config.num_heads,
            dropout=config.dropout,
        )

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through policy network.

        Args:
            state: (batch_size, state_dim)

        Returns:
            language_logits: (batch_size, num_languages)
            token_logits: (batch_size, vocab_size)
        """
        # Encode state
        encoded = self.encoder(state)

        # Predict language and tokens
        language_logits = self.language_head(encoded)
        token_logits = self.token_head(encoded)

        return language_logits, token_logits

    def compute_policy(self, state: torch.Tensor) -> Tuple[torch.distributions.Categorical, torch.distributions.Categorical]:
        """
        Compute policy distributions.

        Args:
            state: (batch_size, state_dim)

        Returns:
            language_dist: Categorical distribution over languages
            token_dist: Categorical distribution over tokens
        """
        language_logits, token_logits = self.forward(state)

        language_dist = torch.distributions.Categorical(logits=language_logits)
        token_dist = torch.distributions.Categorical(logits=token_logits)

        return language_dist, token_dist

    def sample_action(self, state: torch.Tensor) -> Tuple[int, int, torch.Tensor]:
        """
        Sample action from policy.

        Args:
            state: (1, state_dim)

        Returns:
            language_id: Language index (0 or 1)
            token_id: Token index (0-49999)
            log_prob: Log probability of action
        """
        language_dist, token_dist = self.compute_policy(state)

        language_action = language_dist.sample()
        token_action = token_dist.sample()

        log_prob = language_dist.log_prob(language_action) + token_dist.log_prob(token_action)

        return int(language_action.item()), int(token_action.item()), log_prob

    def get_action_log_probs(
        self,
        states: torch.Tensor,
        language_actions: torch.Tensor,
        token_actions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Get log probabilities for given actions.

        Args:
            states: (batch_size, state_dim)
            language_actions: (batch_size,)
            token_actions: (batch_size,)

        Returns:
            log_probs: (batch_size,)
        """
        language_logits, token_logits = self.forward(states)

        language_dist = torch.distributions.Categorical(logits=language_logits)
        token_dist = torch.distributions.Categorical(logits=token_logits)

        language_log_probs = language_dist.log_prob(language_actions)
        token_log_probs = token_dist.log_prob(token_actions)

        return language_log_probs + token_log_probs


class ValueNetwork(nn.Module):
    """Value function network for actor-critic methods."""

    def __init__(self, config: PolicyNetworkConfig):
        super().__init__()
        self.encoder = StateEncoder(
            input_dim=config.state_dim,
            hidden_dim=config.hidden_dim,
            num_layers=config.encoder_layers,
            dropout=config.dropout,
        )
        self.value_head = nn.Linear(config.hidden_dim, 1)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            state: (batch_size, state_dim)

        Returns:
            values: (batch_size, 1)
        """
        encoded = self.encoder(state)
        values = self.value_head(encoded)
        return values.squeeze(-1)
