"""
Training script for RL framework for code-switched speech synthesis.
Version 3.4 December 2024
"""

import torch
import torch.nn as nn
import numpy as np
import yaml
import logging
from pathlib import Path
from typing import Dict, Optional
from tqdm import tqdm
import json

from rl import (
    CodeSwitchedMDP,
    StateBuilder,
    PPOAgent,
    PPOConfig,
    MultiObjectiveReward,
    RewardConfig,
)
from evaluation import EvaluationMetrics
from data import DatasetBuilder, DataLoader

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s'
)
logger = logging.getLogger(__name__)


class TrainingEnvironment:
    """Training environment for the RL agent."""

    def __init__(self, config: Dict, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.config = config
        self.device = device

        # Initialize MDP
        from rl import MDPConfig
        mdp_config = MDPConfig(
            state_dim=config["mdp"]["state_dim"],
            action_dim=config["mdp"]["action_dim"],
            max_episode_length=config["mdp"]["max_episode_length"],
            vocab_size=config["mdp"]["vocab_size"],
        )
        self.mdp = CodeSwitchedMDP(mdp_config)
        self.state_builder = StateBuilder(mdp_config, device=device)

        # Initialize reward function
        reward_config = RewardConfig(
            lambda_grammar=config["reward"]["lambda_grammar"],
            lambda_prosody=config["reward"]["lambda_prosody"],
            lambda_distribution=config["reward"]["lambda_distribution"],
            lambda_diversity=config["reward"]["lambda_diversity"],
        )
        self.reward_fn = MultiObjectiveReward(reward_config, device=device)

        # Initialize agent
        from rl import PolicyNetworkConfig
        policy_config = PolicyNetworkConfig(
            state_dim=config["mdp"]["state_dim"],
            vocab_size=config["mdp"]["vocab_size"],
            num_languages=len(config["data"]["languages"]),
            hidden_dim=512,
        )

        ppo_config = PPOConfig(
            learning_rate=config["rl"]["ppo"]["learning_rate"],
            batch_size=config["rl"]["ppo"]["batch_size"],
            num_epochs=config["rl"]["ppo"]["num_epochs"],
            mini_batches_per_epoch=config["rl"]["ppo"]["mini_batches_per_epoch"],
            epsilon_clip=config["rl"]["ppo"]["epsilon_clip"],
            value_coefficient=config["rl"]["ppo"]["value_coefficient"],
            entropy_coefficient=config["rl"]["ppo"]["entropy_coefficient"],
            device=device,
        )

        self.agent = PPOAgent(policy_config, ppo_config)

        # Initialize evaluation
        self.metrics = EvaluationMetrics()

        # Setup directories
        Path(config["training"]["save_dir"]).mkdir(parents=True, exist_ok=True)
        Path(config["training"]["log_dir"]).mkdir(parents=True, exist_ok=True)

    def generate_episode(self) -> Dict:
        """Generate one episode using current policy."""
        episode_data = {
            "states": [],
            "actions": [],
            "rewards": [],
            "log_probs": [],
            "dones": [],
            "cumulative_reward": 0.0,
        }

        # Initialize state (simplified)
        state = torch.randn(self.mdp.state_dim, device=self.device)

        for step in range(self.mdp.max_episode_length):
            # Select action
            language_id, token_id, log_prob = self.agent.select_action(state)

            # Compute reward (simplified)
            reward = np.random.uniform(-0.1, 1.0)  # Placeholder reward

            # Update state (simplified)
            next_state = torch.randn(self.mdp.state_dim, device=self.device)

            # Check termination
            done = self.mdp.is_terminal(step, token_id)

            # Store transition
            episode_data["states"].append(state)
            episode_data["actions"].append(language_id * self.mdp.vocab_size + token_id)
            episode_data["rewards"].append(reward)
            episode_data["log_probs"].append(log_prob)
            episode_data["dones"].append(done)
            episode_data["cumulative_reward"] += reward

            state = next_state

            if done:
                break

        return episode_data

    def train_epoch(self, num_episodes: int) -> Dict[str, float]:
        """Train for one epoch."""
        logger.info(f"Training epoch with {num_episodes} episodes")

        # Collect episodes
        from rl import Trajectory
        trajectories = []

        for ep in range(num_episodes):
            episode = self.generate_episode()

            # Convert to trajectory
            traj = Trajectory()
            for i in range(len(episode["states"])):
                traj.add_transition(
                    state=episode["states"][i],
                    action=episode["actions"][i],
                    reward=episode["rewards"][i],
                    next_state=episode["states"][(i + 1) % len(episode["states"])],
                    done=episode["dones"][i],
                    log_prob=episode["log_probs"][i],
                )
            trajectories.append(traj)

        # Train agent
        metrics = self.agent.train_epoch(trajectories)

        # Log metrics
        avg_reward = np.mean([t.get_cumulative_reward() for t in trajectories])
        metrics["avg_episode_reward"] = avg_reward

        logger.info(
            f"Epoch metrics - "
            f"Policy Loss: {metrics['policy_loss']:.4f}, "
            f"Value Loss: {metrics['value_loss']:.4f}, "
            f"Avg Reward: {avg_reward:.4f}"
        )

        return metrics

    def run_training(self, num_epochs: int = 100, episodes_per_epoch: int = 256):
        """Run complete training."""
        logger.info("Starting training...")

        training_metrics = {
            "policy_loss": [],
            "value_loss": [],
            "avg_reward": [],
        }

        for epoch in range(num_epochs):
            logger.info(f"\n{'='*50}")
            logger.info(f"Epoch {epoch + 1}/{num_epochs}")
            logger.info(f"{'='*50}")

            # Train epoch
            epoch_metrics = self.train_epoch(episodes_per_epoch)

            # Track metrics
            training_metrics["policy_loss"].append(epoch_metrics["policy_loss"])
            training_metrics["value_loss"].append(epoch_metrics["value_loss"])
            training_metrics["avg_reward"].append(epoch_metrics["avg_episode_reward"])

            # Save checkpoint
            if (epoch + 1) % self.config["training"]["checkpoint_freq"] == 0:
                checkpoint_path = (
                    Path(self.config["training"]["save_dir"]) /
                    f"checkpoint_epoch_{epoch + 1:04d}.pt"
                )
                self.agent.save_checkpoint(str(checkpoint_path))
                logger.info(f"Saved checkpoint to {checkpoint_path}")

        # Save final model
        final_model_path = (
            Path(self.config["training"]["save_dir"]) / "final_model.pt"
        )
        self.agent.save_checkpoint(str(final_model_path))
        logger.info(f"Saved final model to {final_model_path}")

        # Save training metrics
        metrics_path = (
            Path(self.config["training"]["log_dir"]) / "training_metrics.json"
        )
        with open(metrics_path, 'w') as f:
            json.dump(training_metrics, f, indent=2)
        logger.info(f"Saved training metrics to {metrics_path}")

        return training_metrics


def main():
    """Main training function."""
    # Load configuration
    config_path = "config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    logger.info("Configuration loaded")
    logger.info(json.dumps(config, indent=2))

    # Setup device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Create training environment
    env = TrainingEnvironment(config, device=device)

    # Run training
    num_epochs = config["training"]["num_epochs"]
    episodes_per_epoch = config["rl"]["ppo"]["batch_size"]

    training_metrics = env.run_training(
        num_epochs=num_epochs,
        episodes_per_epoch=episodes_per_epoch,
    )

    logger.info("\nTraining completed!")
    logger.info(f"Final policy loss: {training_metrics['policy_loss'][-1]:.4f}")
    logger.info(f"Final value loss: {training_metrics['value_loss'][-1]:.4f}")
    logger.info(f"Final avg reward: {training_metrics['avg_reward'][-1]:.4f}")


if __name__ == "__main__":
    main()
