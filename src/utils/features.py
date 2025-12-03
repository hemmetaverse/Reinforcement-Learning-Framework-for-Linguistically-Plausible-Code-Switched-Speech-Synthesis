"""
Feature extraction for code-switched speech synthesis.
Version 3.4 December 2024
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, List, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class LinguisticFeatureExtractor:
    """Extracts linguistic features (POS, dependencies, morphology)."""

    # POS tags for Hindi and Marathi
    POS_TAGS = {
        'NOUN': 0, 'VERB': 1, 'ADJ': 2, 'ADV': 3, 'PRON': 4,
        'DET': 5, 'ADP': 6, 'CCONJ': 7, 'SCONJ': 8, 'AUX': 9,
        'PART': 10, 'INTJ': 11, 'NUM': 12, 'PROPN': 13, 'X': 14,
        'PUNCT': 15, 'SYM': 16,
    }

    # Dependency relations
    DEP_RELATIONS = {
        'nsubj': 0, 'obj': 1, 'iobj': 2, 'csubj': 3, 'cobj': 4,
        'nmod': 5, 'nmod:tmod': 6, 'nmod:poss': 7, 'acl': 8, 'acl:relcl': 9,
        'advcl': 10, 'advmod': 11, 'discourse': 12, 'aux': 13, 'auxpass': 14,
        'cop': 15, 'mark': 16, 'nmod:npmod': 17, 'nmod:tmod': 18, 'nmod:poss': 19,
        'acl': 20, 'amod': 21, 'compound': 22, 'mwe': 23, 'foreign': 24,
        'goeswith': 25, 'name': 26, 'vocative': 27, 'expl': 28, 'dislocated': 29,
        'root': 30, 'dep': 31, 'punct': 32, 'cc': 33, 'conj': 34,
        'fixed': 35, 'flat': 36, 'case': 37, 'obl': 38, 'orphan': 39,
        'parataxis': 40, 'reparandum': 41,
    }

    # Morphological features
    MORPH_FEATURES = {
        'Case': {'Nom': 0, 'Acc': 1, 'Gen': 2, 'Loc': 3, 'Abl': 4, 'Ins': 5},
        'Gender': {'Masc': 0, 'Fem': 1, 'Neut': 2},
        'Number': {'Sing': 0, 'Plur': 1},
        'Person': {'1': 0, '2': 1, '3': 2},
        'Tense': {'Past': 0, 'Pres': 1, 'Fut': 2},
        'Aspect': {'Perf': 0, 'Impf': 1},
        'Mood': {'Ind': 0, 'Subj': 1, 'Cond': 2, 'Imp': 3},
        'Voice': {'Act': 0, 'Pass': 1, 'Mid': 2},
    }

    def __init__(self):
        self.feature_dim = (
            len(self.POS_TAGS) +  # 17
            len(self.DEP_RELATIONS) +  # 42
            sum(len(v) for v in self.MORPH_FEATURES.values())  # ~197
        )
        assert self.feature_dim == 256, f"Feature dimension mismatch: {self.feature_dim}"

    def extract_pos_features(self, pos_tags: List[str]) -> np.ndarray:
        """Extract POS tag one-hot features."""
        features = np.zeros(len(self.POS_TAGS))
        for pos in pos_tags[-5:]:  # Use last 5 tokens for context
            if pos in self.POS_TAGS:
                features[self.POS_TAGS[pos]] = 1.0
        return features

    def extract_dependency_features(self, dependencies: List[str]) -> np.ndarray:
        """Extract dependency relation features."""
        features = np.zeros(len(self.DEP_RELATIONS))
        for dep in dependencies[-5:]:
            if dep in self.DEP_RELATIONS:
                features[self.DEP_RELATIONS[dep]] = 1.0
        return features

    def extract_morphological_features(self, morph_data: Dict) -> np.ndarray:
        """Extract morphological features."""
        offset = 0
        features = []

        for feature_type, values in self.MORPH_FEATURES.items():
            feature_vector = np.zeros(len(values))
            if feature_type in morph_data:
                value = morph_data[feature_type]
                if value in values:
                    feature_vector[values[value]] = 1.0
            features.append(feature_vector)

        return np.concatenate(features)

    def extract(
        self,
        pos_tags: List[str],
        dependencies: List[str],
        morphology: Dict,
    ) -> torch.Tensor:
        """
        Extract linguistic features.

        Args:
            pos_tags: List of POS tags
            dependencies: List of dependency relations
            morphology: Dictionary of morphological features

        Returns:
            Feature vector of shape (256,)
        """
        pos_features = self.extract_pos_features(pos_tags)
        dep_features = self.extract_dependency_features(dependencies)
        morph_features = self.extract_morphological_features(morphology)

        features = np.concatenate([pos_features, dep_features, morph_features])
        return torch.from_numpy(features).float()


class PhoneticFeatureExtractor(nn.Module):
    """Extracts phonetic features using BiLSTM."""

    def __init__(self, vocab_size: int = 100, hidden_dim: int = 128, num_layers: int = 2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim // 2)
        self.bilstm = nn.LSTM(
            hidden_dim // 2,
            hidden_dim // 2,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
        )
        self.output_dim = hidden_dim

    def forward(self, phoneme_sequences: torch.Tensor) -> torch.Tensor:
        """
        Extract phonetic features.

        Args:
            phoneme_sequences: (batch_size, seq_length) of phoneme indices

        Returns:
            Feature vectors: (batch_size, output_dim)
        """
        # Embed phonemes
        embedded = self.embedding(phoneme_sequences)  # (batch, seq, emb_dim)

        # BiLSTM
        _, (hidden, _) = self.bilstm(embedded)
        # Concatenate forward and backward final states
        features = torch.cat([hidden[-2, :, :], hidden[-1, :, :]], dim=-1)  # (batch, output_dim)

        return features


class PositionalFeatureExtractor:
    """Extracts positional and contextual features."""

    def __init__(self, max_position: int = 50):
        self.max_position = max_position
        self.feature_dim = 254

    def extract(
        self,
        current_position: int,
        utterance_length: int,
        last_switch_position: int = -1,
        next_switch_position: int = -1,
    ) -> torch.Tensor:
        """
        Extract positional features.

        Args:
            current_position: Current position in utterance
            utterance_length: Total utterance length
            last_switch_position: Position of last language switch
            next_switch_position: Predicted next switch position

        Returns:
            Feature vector of shape (254,)
        """
        features = []

        # Normalized position
        normalized_pos = current_position / max(1, utterance_length)
        features.append(normalized_pos)

        # Distance to last switch
        dist_to_last = (current_position - last_switch_position) / max(1, utterance_length)
        features.append(np.clip(dist_to_last, -1.0, 1.0))

        # Distance to next switch
        if next_switch_position >= 0:
            dist_to_next = (next_switch_position - current_position) / max(1, utterance_length)
            features.append(np.clip(dist_to_next, -1.0, 1.0))
        else:
            features.append(0.0)

        # Progress ratio
        progress = current_position / max(1, self.max_position)
        features.append(np.clip(progress, 0.0, 1.0))

        # Sinusoidal positional encoding
        for i in range(125):  # 250 dimensions / 2
            features.append(np.sin(current_position / (10000 ** (2 * i / 250))))
            features.append(np.cos(current_position / (10000 ** (2 * i / 250))))

        assert len(features) == self.feature_dim, f"Feature count mismatch: {len(features)}"
        return torch.from_numpy(np.array(features)).float()


class FeatureExtractor:
    """Complete feature extractor combining all feature types."""

    def __init__(self, phonetic_vocab_size: int = 100):
        self.linguistic_extractor = LinguisticFeatureExtractor()
        self.phonetic_extractor = PhoneticFeatureExtractor(vocab_size=phonetic_vocab_size)
        self.positional_extractor = PositionalFeatureExtractor()

        # Verify dimensions
        assert self.linguistic_extractor.feature_dim == 256
        assert self.phonetic_extractor.output_dim == 256
        assert self.positional_extractor.feature_dim == 254

    def extract_all(
        self,
        prefix_embedding: torch.Tensor,  # (768,)
        current_language: int,  # 0 or 1
        pos_tags: List[str],
        dependencies: List[str],
        morphology: Dict,
        phoneme_sequence: torch.Tensor,  # (seq_length,)
        current_position: int,
        utterance_length: int,
        device: str = "cpu",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Extract all features for state representation.

        Returns:
            prefix_embedding, language_encoding, linguistic_features,
            phonetic_features, positional_features
        """
        # Language encoding
        language_encoding = torch.zeros(2)
        language_encoding[current_language] = 1.0

        # Linguistic features
        linguistic_features = self.linguistic_extractor.extract(
            pos_tags, dependencies, morphology
        )

        # Phonetic features
        phoneme_sequence = phoneme_sequence.unsqueeze(0).to(device)
        with torch.no_grad():
            phonetic_features = self.phonetic_extractor(phoneme_sequence).squeeze(0)

        # Positional features
        positional_features = self.positional_extractor.extract(
            current_position, utterance_length
        )

        return (
            prefix_embedding,
            language_encoding,
            linguistic_features,
            phonetic_features,
            positional_features,
        )
