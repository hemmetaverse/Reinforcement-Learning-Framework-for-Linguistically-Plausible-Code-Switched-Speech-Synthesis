"""
Evaluation metrics for code-switched speech synthesis.
Version 3.4 December 2024
"""

import numpy as np
import torch
from typing import List, Tuple, Dict
from scipy import signal
import logging

logger = logging.getLogger(__name__)


class LinguisticMetrics:
    """Linguistic quality metrics."""

    @staticmethod
    def grammar_score(perplexity: float, max_perplexity: float = 100.0) -> float:
        """Compute grammar score from language model perplexity."""
        return float(np.clip(1.0 / (1.0 + perplexity / max_perplexity), 0.0, 1.0))

    @staticmethod
    def pos_coherence(
        pos_sequence: List[str],
        valid_patterns: List[Tuple[str, str]],
    ) -> float:
        """
        Compute POS sequence coherence.

        Args:
            pos_sequence: List of POS tags
            valid_patterns: List of valid (POS1, POS2) transitions

        Returns:
            Proportion of valid transitions (0-1)
        """
        if len(pos_sequence) < 2:
            return 1.0

        valid_count = 0
        for i in range(len(pos_sequence) - 1):
            if (pos_sequence[i], pos_sequence[i + 1]) in valid_patterns:
                valid_count += 1

        return valid_count / (len(pos_sequence) - 1)

    @staticmethod
    def morphological_agreement(
        features_sequence: List[Dict[str, str]],
        boundary_indices: List[int],
    ) -> float:
        """
        Compute morphological agreement across boundaries.

        Args:
            features_sequence: List of morphological feature dicts
            boundary_indices: Indices where language switches occur

        Returns:
            Proportion of agreed features (0-1)
        """
        if len(boundary_indices) == 0:
            return 1.0

        agreement_scores = []

        for boundary_idx in boundary_indices:
            if boundary_idx == 0 or boundary_idx >= len(features_sequence):
                continue

            before = features_sequence[boundary_idx - 1]
            after = features_sequence[boundary_idx]

            # Count matching features
            matching = 0
            total = 0
            for key in ['Case', 'Gender', 'Number']:
                if key in before and key in after:
                    total += 1
                    if before[key] == after[key]:
                        matching += 1

            if total > 0:
                agreement_scores.append(matching / total)

        if len(agreement_scores) == 0:
            return 1.0

        return float(np.mean(agreement_scores))

    @staticmethod
    def lexical_diversity(tokens: List[int]) -> float:
        """
        Compute lexical diversity (unique trigram ratio).

        Args:
            tokens: List of token indices

        Returns:
            Proportion of unique trigrams (0-1)
        """
        if len(tokens) < 3:
            return 1.0

        trigrams = set()
        for i in range(len(tokens) - 2):
            trigrams.add((tokens[i], tokens[i + 1], tokens[i + 2]))

        max_trigrams = len(tokens) - 2
        return len(trigrams) / max_trigrams


class AcousticMetrics:
    """Acoustic quality metrics."""

    @staticmethod
    def f0_continuity(
        f0_values: np.ndarray,
        boundary_indices: List[int],
        tau: float = 15.0,
    ) -> float:
        """
        Compute F0 continuity at boundaries (standard deviation of F0 changes).

        Args:
            f0_values: F0 contour in Hz
            boundary_indices: Indices of language switches
            tau: Threshold for acceptable F0 change (Hz)

        Returns:
            Standard deviation of F0 changes at boundaries
        """
        if len(boundary_indices) == 0:
            return 0.0

        f0_changes = []

        for boundary_idx in boundary_indices:
            if boundary_idx == 0 or boundary_idx >= len(f0_values):
                continue

            # F0 change at boundary
            f0_change = abs(f0_values[boundary_idx] - f0_values[boundary_idx - 1])
            f0_changes.append(f0_change)

        if len(f0_changes) == 0:
            return 0.0

        # Return exponential penalty
        mean_change = float(np.mean(f0_changes))
        return float(np.exp(-mean_change / tau))

    @staticmethod
    def duration_naturalness(
        durations: np.ndarray,
        boundary_indices: List[int],
    ) -> float:
        """
        Compute duration naturalness at boundaries (Z-score).

        Args:
            durations: Phone durations in ms
            boundary_indices: Indices of language switches

        Returns:
            Average Z-score of boundary durations
        """
        if len(boundary_indices) == 0 or len(durations) < 2:
            return 1.0

        # Compute z-scores
        mean_duration = float(np.mean(durations))
        std_duration = float(np.std(durations))

        if std_duration < 1e-6:
            return 1.0

        z_scores = []
        for boundary_idx in boundary_indices:
            if 0 <= boundary_idx < len(durations):
                z_score = (durations[boundary_idx] - mean_duration) / std_duration
                z_scores.append(abs(z_score))

        if len(z_scores) == 0:
            return 1.0

        return float(1.0 - np.mean(z_scores) / 3.0)

    @staticmethod
    def energy_smoothness(
        energy: np.ndarray,
    ) -> float:
        """
        Compute energy smoothness (inverse of gradient magnitude).

        Args:
            energy: Energy contour in dB

        Returns:
            Energy smoothness score (0-1)
        """
        if len(energy) < 2:
            return 1.0

        # Compute gradient
        gradient = np.diff(energy)
        mean_gradient = float(np.mean(np.abs(gradient)))

        # Normalize
        return float(1.0 - np.clip(mean_gradient / 10.0, 0.0, 1.0))

    @staticmethod
    def spectral_distortion(
        reference_mels: np.ndarray,
        synthetic_mels: np.ndarray,
    ) -> float:
        """
        Compute mel-cepstral distortion.

        Args:
            reference_mels: Reference mel-spectrogram
            synthetic_mels: Synthetic mel-spectrogram

        Returns:
            Mel-cepstral distance in dB
        """
        if reference_mels.shape != synthetic_mels.shape:
            return float('inf')

        # Compute cepstral coefficients
        ref_cepstrum = np.real(np.fft.fft(reference_mels, axis=1))
        syn_cepstrum = np.real(np.fft.fft(synthetic_mels, axis=1))

        # Compute distance
        distance = np.sqrt(np.mean((ref_cepstrum - syn_cepstrum) ** 2))
        return float(distance)

    @staticmethod
    def pesq_score_proxy(synthetic_audio: np.ndarray, reference_audio: np.ndarray) -> float:
        """
        Compute proxy PESQ score using cross-correlation.

        Args:
            synthetic_audio: Synthetic audio waveform
            reference_audio: Reference audio waveform

        Returns:
            PESQ score proxy (2.5-4.5)
        """
        if len(synthetic_audio) != len(reference_audio):
            return 2.5

        # Normalize
        syn_norm = (synthetic_audio - np.mean(synthetic_audio)) / (np.std(synthetic_audio) + 1e-8)
        ref_norm = (reference_audio - np.mean(reference_audio)) / (np.std(reference_audio) + 1e-8)

        # Cross-correlation
        correlation = float(np.mean(syn_norm * ref_norm))
        correlation = np.clip(correlation, -1.0, 1.0)

        # Map to PESQ-like range
        pesq_score = 2.5 + (correlation + 1.0) * (4.5 - 2.5) / 2.0
        return pesq_score


class DistributionMetrics:
    """Distribution matching metrics."""

    @staticmethod
    def switch_position_distribution(
        switch_positions: List[int],
        utterance_lengths: List[int],
        num_bins: int = 4,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute switch position distribution.

        Args:
            switch_positions: List of switch positions
            utterance_lengths: List of utterance lengths
            num_bins: Number of position bins

        Returns:
            real_dist, synthetic_dist: Distributions
        """
        if len(switch_positions) == 0:
            return np.zeros(num_bins), np.zeros(num_bins)

        # Normalize positions
        normalized_positions = []
        for pos, length in zip(switch_positions, utterance_lengths):
            if length > 0:
                normalized_positions.append(pos / length)

        # Histogram
        hist, _ = np.histogram(normalized_positions, bins=num_bins, range=(0, 1))
        dist = hist / np.sum(hist)

        return dist

    @staticmethod
    def kl_divergence(p: np.ndarray, q: np.ndarray, epsilon: float = 1e-10) -> float:
        """Compute KL divergence between two distributions."""
        p = np.clip(p, epsilon, 1.0)
        q = np.clip(q, epsilon, 1.0)
        p = p / np.sum(p)
        q = q / np.sum(q)

        return float(np.sum(p * (np.log(p) - np.log(q))))


class DiversityMetrics:
    """Diversity metrics."""

    @staticmethod
    def unique_ngrams(tokens: List[int], n: int = 3) -> float:
        """
        Compute proportion of unique n-grams.

        Args:
            tokens: List of token indices
            n: N-gram size

        Returns:
            Proportion of unique n-grams (0-1)
        """
        if len(tokens) < n:
            return 1.0

        ngrams = set()
        for i in range(len(tokens) - n + 1):
            ngrams.add(tuple(tokens[i:i + n]))

        max_ngrams = len(tokens) - n + 1
        return len(ngrams) / max_ngrams

    @staticmethod
    def edit_distance(seq1: List[int], seq2: List[int]) -> int:
        """Compute Levenshtein distance between two sequences."""
        m, n = len(seq1), len(seq2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]

        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq1[i - 1] == seq2[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1]
                else:
                    dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])

        return dp[m][n]


class EvaluationMetrics:
    """Unified evaluation metrics."""

    def __init__(self):
        self.linguistic = LinguisticMetrics()
        self.acoustic = AcousticMetrics()
        self.distribution = DistributionMetrics()
        self.diversity = DiversityMetrics()

    def compute_all(
        self,
        generated_utterance: Dict,
        reference_utterance: Dict,
    ) -> Dict[str, float]:
        """
        Compute all evaluation metrics.

        Args:
            generated_utterance: Dictionary with generated utterance data
            reference_utterance: Dictionary with reference utterance data

        Returns:
            Dictionary of metrics
        """
        metrics = {}

        # Linguistic metrics
        if "pos_tags" in generated_utterance:
            metrics["grammar_score"] = self.linguistic.grammar_score(
                generated_utterance.get("perplexity", 1.0)
            )
            metrics["pos_coherence"] = self.linguistic.pos_coherence(
                generated_utterance["pos_tags"],
                reference_utterance.get("valid_patterns", []),
            )
            metrics["morph_agreement"] = self.linguistic.morphological_agreement(
                generated_utterance.get("morphology", []),
                generated_utterance.get("boundary_indices", []),
            )
            metrics["lexical_diversity"] = self.linguistic.lexical_diversity(
                generated_utterance.get("tokens", [])
            )

        # Acoustic metrics
        if "f0" in generated_utterance:
            metrics["f0_continuity"] = self.acoustic.f0_continuity(
                generated_utterance["f0"],
                generated_utterance.get("boundary_indices", []),
            )
            metrics["duration_naturalness"] = self.acoustic.duration_naturalness(
                generated_utterance.get("durations", np.array([])),
                generated_utterance.get("boundary_indices", []),
            )
            metrics["energy_smoothness"] = self.acoustic.energy_smoothness(
                generated_utterance.get("energy", np.array([])),
            )

        # Distribution metrics
        if "switch_positions" in generated_utterance:
            gen_dist = self.distribution.switch_position_distribution(
                generated_utterance["switch_positions"],
                generated_utterance.get("utterance_lengths", [1]),
            )
            ref_dist = self.distribution.switch_position_distribution(
                reference_utterance.get("switch_positions", []),
                reference_utterance.get("utterance_lengths", [1]),
            )
            metrics["kl_divergence"] = self.distribution.kl_divergence(ref_dist, gen_dist)

        # Diversity metrics
        if "tokens" in generated_utterance:
            metrics["unique_trigrams"] = self.diversity.unique_ngrams(
                generated_utterance["tokens"], n=3
            )
            metrics["unique_bigrams"] = self.diversity.unique_ngrams(
                generated_utterance["tokens"], n=2
            )

        return metrics
