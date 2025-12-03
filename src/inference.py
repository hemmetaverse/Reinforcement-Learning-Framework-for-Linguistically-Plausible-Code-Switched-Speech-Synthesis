"""
Inference script for code-switched speech synthesis.
Version 3.4 December 2024
"""

import torch
import yaml
import json
import logging
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from rl import (
    CodeSwitchedMDP,
    PPOAgent,
    PPOConfig,
    PolicyNetworkConfig,
    MDPConfig,
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s'
)
logger = logging.getLogger(__name__)


class InferenceEngine:
    """Inference engine for code-switched speech synthesis."""

    def __init__(self, config_path: str, model_path: str, device: str = "cuda"):
        """
        Initialize inference engine.

        Args:
            config_path: Path to configuration file
            model_path: Path to trained model checkpoint
            device: Device to run inference on
        """
        self.device = device

        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        logger.info("Configuration loaded")

        # Initialize MDP
        mdp_config = MDPConfig(
            state_dim=self.config["mdp"]["state_dim"],
            action_dim=self.config["mdp"]["action_dim"],
            max_episode_length=self.config["mdp"]["max_episode_length"],
            vocab_size=self.config["mdp"]["vocab_size"],
            languages=self.config["data"]["languages"],
        )
        self.mdp = CodeSwitchedMDP(mdp_config)

        # Initialize agent
        policy_config = PolicyNetworkConfig(
            state_dim=self.config["mdp"]["state_dim"],
            vocab_size=self.config["mdp"]["vocab_size"],
            num_languages=len(self.config["data"]["languages"]),
            hidden_dim=512,
        )

        ppo_config = PPOConfig(
            device=device,
        )

        self.agent = PPOAgent(policy_config, ppo_config)

        # Load checkpoint
        self.agent.load_checkpoint(model_path)
        logger.info(f"Loaded model from {model_path}")

        # Set to evaluation mode
        self.agent.policy_network.eval()
        self.agent.value_network.eval()

    def generate_utterance(
        self,
        initial_state: torch.Tensor,
        max_length: Optional[int] = None,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> Tuple[List[int], List[int], float]:
        """
        Generate a code-switched utterance.

        Args:
            initial_state: Initial state vector
            max_length: Maximum utterance length (uses config if None)
            temperature: Sampling temperature
            top_k: Top-k filtering (optional)

        Returns:
            token_ids: List of generated token IDs
            language_ids: List of language IDs for each token
            cumulative_reward: Cumulative reward of the episode
        """
        if max_length is None:
            max_length = self.config["mdp"]["max_episode_length"]

        token_ids = []
        language_ids = []
        cumulative_reward = 0.0

        state = initial_state.to(self.device)

        with torch.no_grad():
            for step in range(max_length):
                # Get action distributions
                lang_logits, token_logits = self.agent.policy_network(state.unsqueeze(0))

                # Apply temperature scaling
                lang_logits = lang_logits / temperature
                token_logits = token_logits / temperature

                # Apply top-k filtering
                if top_k is not None:
                    lang_logits = self._top_k_filtering(lang_logits, top_k)
                    token_logits = self._top_k_filtering(token_logits, top_k)

                # Sample actions
                lang_dist = torch.distributions.Categorical(logits=lang_logits)
                token_dist = torch.distributions.Categorical(logits=token_logits)

                language_id = lang_dist.sample()
                token_id = token_dist.sample()

                language_ids.append(int(language_id.item()))
                token_ids.append(int(token_id.item()))

                # Simulate reward (simplified)
                reward = 0.1 + 0.05 * np.random.random()
                cumulative_reward += reward

                # Update state (simplified)
                state = torch.randn(self.config["mdp"]["state_dim"], device=self.device)

                # Check termination
                if token_id.item() == 0:  # EOS token
                    break

        return token_ids, language_ids, cumulative_reward

    def batch_generate(
        self,
        batch_size: int = 32,
        max_length: Optional[int] = None,
        temperature: float = 1.0,
    ) -> List[Dict]:
        """
        Generate a batch of utterances.

        Args:
            batch_size: Number of utterances to generate
            max_length: Maximum length per utterance
            temperature: Sampling temperature

        Returns:
            List of generation results
        """
        logger.info(f"Generating {batch_size} utterances...")
        results = []

        for i in range(batch_size):
            # Initialize random state
            initial_state = torch.randn(self.config["mdp"]["state_dim"])

            # Generate utterance
            tokens, languages, reward = self.generate_utterance(
                initial_state,
                max_length=max_length,
                temperature=temperature,
            )

            results.append({
                "utterance_id": i,
                "tokens": tokens,
                "languages": languages,
                "num_switches": sum(1 for j in range(len(languages) - 1) if languages[j] != languages[j + 1]),
                "cumulative_reward": float(reward),
            })

            if (i + 1) % 10 == 0:
                logger.info(f"Generated {i + 1}/{batch_size} utterances")

        return results

    @staticmethod
    def _top_k_filtering(logits: torch.Tensor, top_k: int) -> torch.Tensor:
        """Apply top-k filtering to logits."""
        if top_k <= 0:
            return logits

        # Get top-k values and indices
        top_k_logits, top_k_indices = torch.topk(logits, top_k, dim=-1)

        # Mask out non-top-k values
        mask = torch.full_like(logits, float('-inf'))
        mask.scatter_(-1, top_k_indices, top_k_logits)

        return mask

    def save_results(self, results: List[Dict], output_dir: str):
        """Save generation results."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save JSON results
        json_path = output_path / "generations.json"
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Saved results to {json_path}")

        # Save statistics
        num_utterances = len(results)
        avg_reward = np.mean([r["cumulative_reward"] for r in results])
        avg_switches = np.mean([r["num_switches"] for r in results])

        stats = {
            "num_utterances": num_utterances,
            "avg_cumulative_reward": float(avg_reward),
            "avg_num_switches": float(avg_switches),
        }

        stats_path = output_path / "statistics.json"
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        logger.info(f"Saved statistics to {stats_path}")


def main():
    """Main inference function."""
    # Paths
    config_path = "config.yaml"
    model_path = "./checkpoints/final_model.pt"
    output_dir = "./results"

    # Check if model exists
    if not Path(model_path).exists():
        logger.error(f"Model not found at {model_path}")
        logger.info("Please run training first with: python src/train.py")
        return

    # Setup device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Create inference engine
    engine = InferenceEngine(config_path, model_path, device=device)

    # Generate utterances
    results = engine.batch_generate(
        batch_size=10,
        temperature=0.7,
    )

    # Save results
    engine.save_results(results, output_dir)

    # Print summary
    logger.info("\nGeneration Summary:")
    logger.info(f"Total utterances: {len(results)}")
    logger.info(f"Avg switches: {np.mean([r['num_switches'] for r in results]):.2f}")
    logger.info(f"Avg reward: {np.mean([r['cumulative_reward'] for r in results]):.4f}")


if __name__ == "__main__":
    main()
