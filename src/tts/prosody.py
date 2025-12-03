"""
Boundary-aware prosody predictor for code-switched TTS.
Version 3.4 December 2024
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional
import numpy as np


class BoundaryAttention(nn.Module):
    """Attention mechanism focused on switch boundaries."""

    def __init__(self, hidden_dim: int, num_heads: int = 8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        assert hidden_dim % num_heads == 0

        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)

        self.fc_out = nn.Linear(hidden_dim, hidden_dim)

    def forward(
        self,
        values: torch.Tensor,
        keys: torch.Tensor,
        queries: torch.Tensor,
        boundary_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            values: (batch_size, seq_len, hidden_dim)
            keys: (batch_size, seq_len, hidden_dim)
            queries: (batch_size, seq_len, hidden_dim)
            boundary_mask: (batch_size, seq_len) - 1 for boundary positions

        Returns:
            output: (batch_size, seq_len, hidden_dim)
        """
        batch_size = queries.shape[0]

        # Linear projections
        Q = self.query(queries)
        K = self.key(keys)
        V = self.value(values)

        # Reshape for multi-head attention
        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        # Attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.head_dim)

        # Apply boundary mask if provided
        if boundary_mask is not None:
            boundary_mask = boundary_mask.unsqueeze(1).unsqueeze(1)
            scores = scores.masked_fill(boundary_mask == 0, float('-inf'))

        # Attention weights
        attention_weights = torch.softmax(scores, dim=-1)

        # Apply attention to values
        context = torch.matmul(attention_weights, V)

        # Reshape back
        context = context.transpose(1, 2).contiguous()
        context = context.view(batch_size, -1, self.hidden_dim)

        # Final linear layer
        output = self.fc_out(context)

        return output


class BoundaryAwareProsodyPredictor(nn.Module):
    """Predicts F0, duration, and energy with boundary awareness."""

    def __init__(
        self,
        hidden_dim: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        dropout: float = 0.1,
        num_mels: int = 80,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Input projection
        self.input_projection = nn.Linear(num_mels + 2, hidden_dim)  # +2 for boundary flags

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Boundary attention
        self.boundary_attention = BoundaryAttention(hidden_dim, num_heads)

        # Output heads
        self.f0_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self.duration_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self.energy_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        mel_spectrogram: torch.Tensor,
        boundary_indices: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Predict prosody features.

        Args:
            mel_spectrogram: (batch_size, seq_len, num_mels)
            boundary_indices: (batch_size, seq_len) - 1 for boundaries, 0 otherwise

        Returns:
            f0: (batch_size, seq_len, 1)
            duration: (batch_size, seq_len, 1)
            energy: (batch_size, seq_len, 1)
        """
        batch_size, seq_len, num_mels = mel_spectrogram.shape

        # Create boundary flags
        if boundary_indices is None:
            boundary_indices = torch.zeros(batch_size, seq_len, device=mel_spectrogram.device)

        # Add boundary information to input
        boundary_flags = boundary_indices.unsqueeze(-1).float()
        # Add distance-to-boundary feature
        distance_to_boundary = self._compute_distance_to_boundary(boundary_indices)
        distance_to_boundary = distance_to_boundary.unsqueeze(-1).float()

        # Concatenate with mel-spectrogram
        x = torch.cat([mel_spectrogram, boundary_flags, distance_to_boundary], dim=-1)

        # Project to hidden dimension
        x = self.input_projection(x)  # (batch_size, seq_len, hidden_dim)

        # Transformer encoding
        x = self.transformer_encoder(x)  # (batch_size, seq_len, hidden_dim)

        # Apply boundary-aware attention
        if boundary_indices is not None:
            boundary_mask = (boundary_indices > 0).unsqueeze(1)
        else:
            boundary_mask = None

        x = self.boundary_attention(x, x, x, boundary_mask)

        # Predict prosody features
        f0 = self.f0_predictor(x)  # (batch_size, seq_len, 1)
        duration = self.duration_predictor(x)  # (batch_size, seq_len, 1)
        energy = self.energy_predictor(x)  # (batch_size, seq_len, 1)

        # Ensure positive outputs
        duration = torch.nn.functional.softplus(duration) + 0.5
        energy = torch.nn.functional.softplus(energy)

        return f0, duration, energy

    @staticmethod
    def _compute_distance_to_boundary(boundary_indices: torch.Tensor) -> torch.Tensor:
        """Compute distance to nearest boundary."""
        batch_size, seq_len = boundary_indices.shape
        distance = torch.zeros_like(boundary_indices, dtype=torch.float32)

        for b in range(batch_size):
            for t in range(seq_len):
                # Find nearest boundary
                boundary_positions = (boundary_indices[b] > 0).nonzero(as_tuple=True)[0]

                if len(boundary_positions) == 0:
                    distance[b, t] = seq_len
                else:
                    min_dist = min(abs(t - bp.item()) for bp in boundary_positions)
                    distance[b, t] = min_dist

        return distance


class ProsodyVariantGenerator(nn.Module):
    """Generates multiple prosodic variants for variant selection."""

    def __init__(self, hidden_dim: int = 512):
        super().__init__()

        # Pitch variation predictor
        self.pitch_variation = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),  # Range [0, 1]
        )

        # Duration scale predictor
        self.duration_scale = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.ReLU(),
        )

        # Energy boost predictor
        self.energy_boost = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, encoded_features: torch.Tensor, num_variants: int = 3) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate variant prosody parameters.

        Args:
            encoded_features: (batch_size, hidden_dim)
            num_variants: Number of variants to generate

        Returns:
            pitch_variations: (batch_size, num_variants)
            duration_scales: (batch_size, num_variants)
            energy_boosts: (batch_size, num_variants)
        """
        batch_size = encoded_features.shape[0]

        pitch_variations = []
        duration_scales = []
        energy_boosts = []

        for _ in range(num_variants):
            # Predict base variant
            pitch_var = self.pitch_variation(encoded_features)  # (batch_size, 1)
            duration_scale = self.duration_scale(encoded_features)  # (batch_size, 1)
            energy_boost = self.energy_boost(encoded_features)  # (batch_size, 1)

            pitch_variations.append(pitch_var)
            duration_scales.append(duration_scale)
            energy_boosts.append(energy_boost)

        # Stack variants
        pitch_variations = torch.cat(pitch_variations, dim=-1)  # (batch_size, num_variants)
        duration_scales = torch.cat(duration_scales, dim=-1)  # (batch_size, num_variants)
        energy_boosts = torch.cat(energy_boosts, dim=-1)  # (batch_size, num_variants)

        return pitch_variations, duration_scales, energy_boosts


class LearnedVariantCritic(nn.Module):
    """Learned critic for selecting best prosodic variant."""

    def __init__(self, hidden_dim: int = 512, encoder_frozen: bool = True):
        super().__init__()

        # Frozen encoder (pretrained wav2vec style)
        self.encoder = nn.Linear(512, hidden_dim)  # Placeholder encoder
        self.encoder.requires_grad = not encoder_frozen

        # Scorer network
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),  # Range [0, 1]
        )

    def forward(self, audio_representations: torch.Tensor) -> torch.Tensor:
        """
        Score audio variants.

        Args:
            audio_representations: (batch_size, num_variants, hidden_dim)

        Returns:
            scores: (batch_size, num_variants)
        """
        batch_size, num_variants, hidden_dim = audio_representations.shape

        scores = []
        for variant_idx in range(num_variants):
            # Encode variant
            variant_rep = audio_representations[:, variant_idx, :]  # (batch_size, hidden_dim)
            encoded = self.encoder(variant_rep)  # (batch_size, hidden_dim)

            # Score variant
            score = self.scorer(encoded)  # (batch_size, 1)
            scores.append(score)

        scores = torch.cat(scores, dim=-1)  # (batch_size, num_variants)

        return scores
