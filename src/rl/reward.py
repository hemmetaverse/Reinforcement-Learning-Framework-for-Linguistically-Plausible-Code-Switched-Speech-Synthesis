"""
Multi-objective reward function for code-switched speech synthesis.
Version 3.4 December 2024
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass
from scipy.special import kl_div


@dataclass
class RewardConfig:
    """Reward configuration."""
    lambda_grammar: float = 0.40
    lambda_prosody: float = 0.30
    lambda_distribution: float = 0.20
    lambda_diversity: float = 0.10

    # Grammar reward
    alpha_perplexity: float = 0.5
    alpha_pos_coherence: float = 0.3
    alpha_morph_agreement: float = 0.2

    # Prosody reward
    beta_f0_continuity: float = 0.5
    beta_duration: float = 0.3
    beta_energy: float = 0.2
    f0_tau: float = 15.0
    max_z_score: float = 3.0

    # Distribution
    kl_max: float = 5.0
    update_frequency: int = 100


class GrammarReward:
    """Computes grammatical plausibility reward."""

    def __init__(self, config: RewardConfig, device: str = "cpu"):
        self.config = config
        self.device = device

    def compute(
        self,
        perplexity: float,
        pos_coherence: float,
        morph_agreement: float,
    ) -> float:
        """
        Compute grammar reward.

        Args:
            perplexity: Language model perplexity (lower is better)
            pos_coherence: POS sequence coherence (0-1)
            morph_agreement: Morphological agreement ratio (0-1)

        Returns:
            Grammar reward in range [0, 1]
        """
        # Normalize perplexity (inverse)
        ppl_reward = np.clip(1.0 / (1.0 + perplexity), 0.0, 1.0)

        # POS coherence is already binary
        pos_reward = float(pos_coherence)

        # Morphological agreement
        morph_reward = float(morph_agreement)

        # Weighted combination
        grammar_reward = (
            self.config.alpha_perplexity * ppl_reward +
            self.config.alpha_pos_coherence * pos_reward +
            self.config.alpha_morph_agreement * morph_reward
        )

        return np.clip(grammar_reward, 0.0, 1.0)


class ProsodyReward:
    """Computes prosodic naturalness reward."""

    def __init__(self, config: RewardConfig, device: str = "cpu"):
        self.config = config
        self.device = device

    def compute(
        self,
        f0_std: float,
        duration_z_score: float,
        energy_gradient: float,
    ) -> float:
        """
        Compute prosody reward.

        Args:
            f0_std: Standard deviation of F0 changes (Hz)
            duration_z_score: Z-score of boundary duration
            energy_gradient: Energy gradient magnitude

        Returns:
            Prosody reward in range [0, 1]
        """
        # F0 continuity: exponential penalty for large jumps
        f0_reward = np.exp(-f0_std / self.config.f0_tau)

        # Duration naturalness: penalize extreme values
        duration_reward = 1.0 - np.clip(
            np.abs(duration_z_score) / self.config.max_z_score, 0.0, 1.0
        )

        # Energy smoothness: penalize large gradients
        energy_reward = 1.0 - np.clip(energy_gradient / 10.0, 0.0, 1.0)

        # Weighted combination
        prosody_reward = (
            self.config.beta_f0_continuity * f0_reward +
            self.config.beta_duration * duration_reward +
            self.config.beta_energy * energy_reward
        )

        return np.clip(prosody_reward, 0.0, 1.0)


class DistributionMatchingReward:
    """Computes distribution matching reward."""

    def __init__(self, config: RewardConfig, device: str = "cpu"):
        self.config = config
        self.device = device
        self.switch_position_dist = None
        self.language_ratio_dist = None
        self.pos_boundary_dist = None

    def set_reference_distribution(
        self,
        switch_positions: np.ndarray,
        language_ratios: np.ndarray,
        pos_boundaries: np.ndarray,
    ):
        """Set reference distribution from real data."""
        self.switch_position_dist = self._compute_distribution(switch_positions)
        self.language_ratio_dist = self._compute_distribution(language_ratios)
        self.pos_boundary_dist = self._compute_distribution(pos_boundaries)

    def compute(
        self,
        switch_position: int,
        language_ratio: float,
        pos_boundary: int,
    ) -> float:
        """
        Compute distribution matching reward using KL divergence.

        Args:
            switch_position: Position of language switch
            language_ratio: Ratio of Hindi tokens (0-1)
            pos_boundary: POS tag pair at boundary

        Returns:
            Distribution matching reward
        """
        if self.switch_position_dist is None:
            # No reference distribution available
            return 0.0

        # Compute KL divergence from synthetic to real
        kl_div_total = 0.0

        # Switch position KL
        synthetic_sp = np.array([switch_position])
        kl_sp = self._kl_divergence(
            self.switch_position_dist,
            self._compute_distribution(synthetic_sp)
        )
        kl_div_total += kl_sp

        # Language ratio KL
        synthetic_lr = np.array([language_ratio])
        kl_lr = self._kl_divergence(
            self.language_ratio_dist,
            self._compute_distribution(synthetic_lr)
        )
        kl_div_total += kl_lr

        # Average KL divergence
        kl_div_avg = kl_div_total / 2.0

        # Convert to reward (lower KL = higher reward)
        distribution_reward = max(0.0, 1.0 - kl_div_avg / self.config.kl_max)

        return np.clip(distribution_reward, 0.0, 1.0)

    @staticmethod
    def _compute_distribution(values: np.ndarray) -> np.ndarray:
        """Compute empirical distribution from values."""
        if len(values) == 0:
            return np.array([])
        hist, _ = np.histogram(values, bins=10, density=True)
        return hist / np.sum(hist)

    @staticmethod
    def _kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
        """Compute KL divergence between two distributions."""
        # Ensure same length
        min_len = min(len(p), len(q))
        p_trimmed = p[:min_len]
        q_trimmed = q[:min_len]

        # Add small epsilon to avoid log(0)
        epsilon = 1e-10
        p_trimmed = np.clip(p_trimmed, epsilon, 1.0)
        q_trimmed = np.clip(q_trimmed, epsilon, 1.0)

        # KL divergence
        return np.sum(p_trimmed * (np.log(p_trimmed) - np.log(q_trimmed)))


class DiversityReward:
    """Computes diversity reward based on policy entropy."""

    def __init__(self, config: RewardConfig, device: str = "cpu"):
        self.config = config
        self.device = device

    def compute(self, policy_logits: torch.Tensor) -> float:
        """
        Compute diversity reward from policy entropy.

        Args:
            policy_logits: Policy logits from network (batch_size, action_dim)

        Returns:
            Diversity reward in range [0, 1]
        """
        # Compute entropy
        policy = torch.softmax(policy_logits, dim=-1)
        entropy = -(policy * torch.log(policy + 1e-10)).sum(dim=-1).mean()

        # Normalize by maximum entropy
        max_entropy = np.log(policy_logits.shape[-1])
        normalized_entropy = float(entropy / max_entropy)

        return np.clip(normalized_entropy, 0.0, 1.0)


class MultiObjectiveReward:
    """Combines multiple reward objectives."""

    def __init__(self, config: RewardConfig, device: str = "cpu"):
        self.config = config
        self.device = device

        self.grammar_reward = GrammarReward(config, device)
        self.prosody_reward = ProsodyReward(config, device)
        self.distribution_reward = DistributionMatchingReward(config, device)
        self.diversity_reward = DiversityReward(config, device)

    def compute(
        self,
        grammar_score: float = 0.0,
        prosody_score: float = 0.0,
        distribution_score: float = 0.0,
        diversity_score: float = 0.0,
        perplexity: float = 1.0,
        pos_coherence: float = 0.0,
        morph_agreement: float = 0.0,
        f0_std: float = 0.0,
        duration_z_score: float = 0.0,
        energy_gradient: float = 0.0,
        policy_logits: Optional[torch.Tensor] = None,
    ) -> float:
        """
        Compute composite multi-objective reward.

        Returns:
            Combined reward in range [-1, 1]
        """
        # Compute individual rewards
        if perplexity > 0:
            grammar_reward = self.grammar_reward.compute(
                perplexity, pos_coherence, morph_agreement
            )
        else:
            grammar_reward = grammar_score

        prosody_reward = self.prosody_reward.compute(
            f0_std, duration_z_score, energy_gradient
        )

        distribution_reward = distribution_score

        if policy_logits is not None:
            diversity_reward = self.diversity_reward.compute(policy_logits)
        else:
            diversity_reward = diversity_score

        # Weighted combination
        composite_reward = (
            self.config.lambda_grammar * grammar_reward +
            self.config.lambda_prosody * prosody_reward +
            self.config.lambda_distribution * distribution_reward +
            self.config.lambda_diversity * diversity_reward
        )

        return np.clip(composite_reward, -1.0, 1.0)

    def set_reference_distribution(
        self,
        switch_positions: np.ndarray,
        language_ratios: np.ndarray,
        pos_boundaries: np.ndarray,
    ):
        """Set reference distribution for distribution matching reward."""
        self.distribution_reward.set_reference_distribution(
            switch_positions, language_ratios, pos_boundaries
        )
