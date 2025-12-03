"""
Data loaders for code-switched speech synthesis.
Version 3.4 December 2024
"""

import torch
import numpy as np
import librosa
import soundfile as sf
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import logging
import pickle

logger = logging.getLogger(__name__)


class CodeSwitchedDataset:
    """Dataset for code-switched speech."""

    def __init__(
        self,
        audio_paths: List[str],
        text_paths: List[str],
        metadata_paths: Optional[List[str]] = None,
        sample_rate: int = 16000,
        max_length: int = 50,
    ):
        """
        Initialize dataset.

        Args:
            audio_paths: List of paths to audio files
            text_paths: List of paths to text files
            metadata_paths: List of paths to metadata files
            sample_rate: Sample rate for audio
            max_length: Maximum utterance length in tokens
        """
        self.audio_paths = audio_paths
        self.text_paths = text_paths
        self.metadata_paths = metadata_paths or [None] * len(audio_paths)
        self.sample_rate = sample_rate
        self.max_length = max_length

        assert len(audio_paths) == len(text_paths) == len(self.metadata_paths)
        self.length = len(audio_paths)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Dict:
        """Get item from dataset."""
        audio_path = self.audio_paths[idx]
        text_path = self.text_paths[idx]
        metadata_path = self.metadata_paths[idx]

        # Load audio
        try:
            audio, sr = librosa.load(audio_path, sr=self.sample_rate)
        except Exception as e:
            logger.error(f"Error loading audio {audio_path}: {e}")
            audio = np.zeros(self.sample_rate)

        # Load text
        try:
            with open(text_path, 'r', encoding='utf-8') as f:
                tokens = list(map(int, f.read().strip().split()))
        except Exception as e:
            logger.error(f"Error loading text {text_path}: {e}")
            tokens = []

        # Load metadata if available
        metadata = {}
        if metadata_path and Path(metadata_path).exists():
            try:
                with open(metadata_path, 'rb') as f:
                    metadata = pickle.load(f)
            except Exception as e:
                logger.error(f"Error loading metadata {metadata_path}: {e}")

        # Pad or truncate tokens
        padded_tokens = np.zeros(self.max_length, dtype=np.int32)
        padded_tokens[:min(len(tokens), self.max_length)] = tokens[:self.max_length]

        return {
            "audio": torch.from_numpy(audio).float(),
            "tokens": torch.from_numpy(padded_tokens).long(),
            "metadata": metadata,
            "path": audio_path,
        }


class DataLoader:
    """Custom data loader with batching."""

    def __init__(
        self,
        dataset: CodeSwitchedDataset,
        batch_size: int = 32,
        shuffle: bool = True,
        drop_last: bool = False,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.indices = np.arange(len(dataset))

    def __iter__(self):
        """Iterate over batches."""
        if self.shuffle:
            np.random.shuffle(self.indices)

        for start_idx in range(0, len(self.dataset), self.batch_size):
            end_idx = min(start_idx + self.batch_size, len(self.dataset))

            if self.drop_last and end_idx - start_idx < self.batch_size:
                break

            batch_indices = self.indices[start_idx:end_idx]
            batch = self._create_batch([self.dataset[i] for i in batch_indices])

            yield batch

    @staticmethod
    def _create_batch(items: List[Dict]) -> Dict[str, torch.Tensor]:
        """Create a batch from items."""
        # Stack tensors
        batch = {}

        if "audio" in items[0]:
            max_audio_len = max(len(item["audio"]) for item in items)
            audios = []
            for item in items:
                audio = item["audio"]
                padded = torch.zeros(max_audio_len)
                padded[:len(audio)] = audio
                audios.append(padded)
            batch["audio"] = torch.stack(audios)

        if "tokens" in items[0]:
            batch["tokens"] = torch.stack([item["tokens"] for item in items])

        return batch

    def __len__(self) -> int:
        """Get number of batches."""
        num_batches = len(self.dataset) // self.batch_size
        if not self.drop_last and len(self.dataset) % self.batch_size != 0:
            num_batches += 1
        return num_batches


class DatasetBuilder:
    """Builder for creating datasets."""

    @staticmethod
    def from_directory(
        audio_dir: str,
        text_dir: str,
        metadata_dir: Optional[str] = None,
        sample_rate: int = 16000,
        max_length: int = 50,
    ) -> CodeSwitchedDataset:
        """
        Build dataset from directory structure.

        Expected structure:
            audio_dir/
                utterance1.wav
                utterance2.wav
            text_dir/
                utterance1.txt  (space-separated token indices)
                utterance2.txt
        """
        audio_path = Path(audio_dir)
        text_path = Path(text_dir)

        # Find all audio files
        audio_files = sorted(audio_path.glob("*.wav")) + sorted(audio_path.glob("*.mp3"))

        audio_paths = [str(f) for f in audio_files]
        text_paths = []
        metadata_paths = []

        for audio_file in audio_files:
            text_file = text_path / f"{audio_file.stem}.txt"
            if text_file.exists():
                text_paths.append(str(text_file))
            else:
                logger.warning(f"Missing text file for {audio_file}")
                text_paths.append(None)

            if metadata_dir:
                metadata_file = Path(metadata_dir) / f"{audio_file.stem}.pkl"
                if metadata_file.exists():
                    metadata_paths.append(str(metadata_file))
                else:
                    metadata_paths.append(None)
            else:
                metadata_paths.append(None)

        # Filter out items with missing text
        valid_indices = [i for i, tp in enumerate(text_paths) if tp is not None]
        audio_paths = [audio_paths[i] for i in valid_indices]
        text_paths = [text_paths[i] for i in valid_indices]
        metadata_paths = [metadata_paths[i] for i in valid_indices]

        logger.info(f"Created dataset with {len(audio_paths)} samples")

        return CodeSwitchedDataset(
            audio_paths,
            text_paths,
            metadata_paths,
            sample_rate=sample_rate,
            max_length=max_length,
        )

    @staticmethod
    def train_val_test_split(
        dataset: CodeSwitchedDataset,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
    ) -> Tuple[CodeSwitchedDataset, CodeSwitchedDataset, CodeSwitchedDataset]:
        """
        Split dataset into train, validation, and test sets.

        Args:
            dataset: Original dataset
            train_ratio: Proportion for training
            val_ratio: Proportion for validation
            test_ratio: Proportion for testing
            seed: Random seed

        Returns:
            train_dataset, val_dataset, test_dataset
        """
        np.random.seed(seed)
        indices = np.arange(len(dataset))
        np.random.shuffle(indices)

        n_train = int(len(dataset) * train_ratio)
        n_val = int(len(dataset) * val_ratio)

        train_idx = indices[:n_train]
        val_idx = indices[n_train:n_train + n_val]
        test_idx = indices[n_train + n_val:]

        def create_subset(idx_list):
            audio_paths = [dataset.audio_paths[i] for i in idx_list]
            text_paths = [dataset.text_paths[i] for i in idx_list]
            metadata_paths = [dataset.metadata_paths[i] for i in idx_list]

            return CodeSwitchedDataset(
                audio_paths,
                text_paths,
                metadata_paths,
                dataset.sample_rate,
                dataset.max_length,
            )

        train_dataset = create_subset(train_idx)
        val_dataset = create_subset(val_idx)
        test_dataset = create_subset(test_idx)

        logger.info(
            f"Split dataset: train={len(train_dataset)}, "
            f"val={len(val_dataset)}, test={len(test_dataset)}"
        )

        return train_dataset, val_dataset, test_dataset
