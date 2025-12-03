# Reinforcement Learning Framework for Linguistically-Plausible Code-Switched Speech Synthesis

**Version 3.4 December 2024**

An end-to-end RL-based framework for generating high-quality code-switched speech in low-resource settings.

## Overview

This framework addresses the critical data scarcity problem in code-switched automatic speech recognition (ASR) by formulating synthetic data generation as a **Markov Decision Process (MDP)** with **multi-objective rewards** that balance:

- **Linguistic plausibility** (grammar, morphology)
- **Prosodic naturalness** (F0, duration, energy)
- **Distribution matching** (real-world switch patterns)
- **Output diversity** (prevent mode collapse)

### Key Results

- **4.1/5.0** human quality ratings (vs 3.2/5.0 TTS baselines)
- **23.9% relative WER improvement** on Hindi-Marathi ASR
- **10,800 utterances** generated (32 hours of speech)
- **46.6% improvement** in F0 continuity at switch boundaries

## Project Structure

```
.
├── config.yaml              # Configuration file
├── requirements.txt         # Dependencies
├── README.md               # This file
├── src/
│   ├── __init__.py
│   ├── train.py           # Training script
│   ├── inference.py       # Inference script
│   ├── rl/               # RL components
│   │   ├── __init__.py
│   │   ├── mdp.py        # MDP formulation
│   │   ├── reward.py     # Multi-objective reward
│   │   ├── policy_network.py  # Policy architecture
│   │   └── agents.py     # RL agents (PPO, DQN, SARSA)
│   ├── evaluation/        # Evaluation metrics
│   │   ├── __init__.py
│   │   └── metrics.py    # Linguistic, acoustic, diversity metrics
│   ├── data/             # Data loading
│   │   ├── __init__.py
│   │   └── loaders.py    # Dataset and DataLoader
│   ├── tts/              # Text-to-Speech
│   │   ├── __init__.py
│   │   └── prosody.py    # Boundary-aware prosody predictor
│   └── utils/            # Utilities
│       ├── __init__.py
│       └── features.py   # Feature extraction
├── checkpoints/          # Saved model checkpoints
├── logs/                 # Training logs
└── results/              # Generation results
```

## Installation

### Requirements

- Python 3.8+
- PyTorch 2.0+
- librosa, soundfile for audio processing
- stanza for linguistic analysis
- transformers for XLM-RoBERTa embeddings

### Setup

```bash
# Clone repository
cd Reinforcement-Learning-Framework-for-Linguistically-Plausible-Code-Switched-Speech-Synthesis

# Install dependencies
pip install -r requirements.txt

# Download required models (one-time)
python -c "import stanza; stanza.download('hi')"  # Hindi
python -c "import stanza; stanza.download('mr')"  # Marathi
```

## Quick Start

### 1. Training

Train the RL agent from scratch:

```bash
cd src
python train.py
```

Configuration can be modified in `config.yaml`:

```yaml
training:
  num_epochs: 100
  batch_size: 256
  learning_rate: 3e-4

reward:
  lambda_grammar: 0.40
  lambda_prosody: 0.30
  lambda_distribution: 0.20
  lambda_diversity: 0.10
```

### 2. Inference

Generate code-switched utterances using trained model:

```bash
cd src
python inference.py
```

Results saved to `results/generations.json`

### 3. Example Usage

```python
import torch
import yaml
from src.rl import PPOAgent, PolicyNetworkConfig, PPOConfig
from src.inference import InferenceEngine

# Load configuration
with open("config.yaml") as f:
    config = yaml.safe_load(f)

# Create inference engine
engine = InferenceEngine(
    config_path="config.yaml",
    model_path="checkpoints/final_model.pt",
    device="cuda"
)

# Generate utterances
results = engine.batch_generate(
    batch_size=10,
    temperature=0.7,
    max_length=50
)

# Print results
for result in results:
    print(f"Tokens: {result['tokens']}")
    print(f"Languages: {result['languages']}")
    print(f"Num switches: {result['num_switches']}")
    print(f"Reward: {result['cumulative_reward']:.4f}")
```

## Core Components

### 1. MDP Formulation

**State Space (1536-dim):**
- Prefix embeddings (768-dim): XLM-RoBERTa contextualized representations
- Language encoding (2-dim): One-hot current language
- Linguistic features (256-dim): POS tags, dependencies, morphology
- Phonetic features (256-dim): BiLSTM over phoneme sequences
- Positional features (254-dim): Position, boundaries, progress

**Action Space:**
Factorized action space for efficient exploration:
- Language choice: 2 options (Hindi/Marathi)
- Word selection: 50,000 BPE tokens

### 2. Multi-Objective Reward

```
R_total = λ_gram * R_gram + λ_pros * R_pros + λ_dist * R_dist + λ_div * R_div

R_gram = α_ppl * (perplexity)^-1 + α_pos * (POS_coherence) + α_morph * (agreement)
R_pros = β_f0 * exp(-σ(ΔF0)/τ) + β_dur * duration_naturalness + β_energy * energy_smooth
R_dist = -KL(P_synthetic || P_real)
R_div = H(π(a|s))  # Policy entropy
```

### 3. RL Algorithms

Implemented algorithms for comparison:

- **PPO (Proximal Policy Optimization)** - Primary algorithm
  - Trust region clipping (ε=0.2)
  - Generalized Advantage Estimation
  - Curriculum learning (exploration → exploitation)

- **DQN (Double Deep Q-Network)** - Baseline
  - Experience replay buffer
  - Target network
  - ε-greedy exploration

- **SARSA** - On-policy baseline
  - Conservative TD updates
  - Policy evaluation

### 4. Boundary-Aware Prosody

Specialized TTS extension for code-switching:

```
F0(t) = F0_base(t) + α(t) * F0_boundary(t)

where α(t) = sigmoid(d_boundary / τ)
```

- Attention mechanism focused on switch boundaries
- Separate F0, duration, energy predictors
- Multi-variant generation + learned critic

### 5. Evaluation Metrics

**Linguistic Quality:**
- Grammar score (LM perplexity)
- POS coherence (valid transitions)
- Morphological agreement
- Lexical diversity

**Acoustic Quality:**
- F0 continuity (Hz)
- Duration naturalness (Z-score)
- Energy smoothness
- PESQ score proxy

**Distribution Matching:**
- KL divergence from real data
- Switch position distribution
- Language ratio distribution

## Configuration

Key configuration parameters in `config.yaml`:

### MDP
```yaml
mdp:
  state_dim: 1536
  action_dim: 100000
  max_episode_length: 50
  vocab_size: 50000
```

### Reward Weights
```yaml
reward:
  lambda_grammar: 0.40
  lambda_prosody: 0.30
  lambda_distribution: 0.20
  lambda_diversity: 0.10
```

### Training
```yaml
training:
  num_epochs: 100
  batch_size: 256
  learning_rate: 3e-4
  checkpoint_freq: 10
```

## Results

### Comparative Performance

| Method | Grammar | Prosody | WER Improvement |
|--------|---------|---------|-----------------|
| Real Data | 0.93 | 4.2 | - |
| TTS-Splice | 0.78 | 3.8 | +8.2% |
| GPT-4-Text | 0.84 | 3.1 | +11.5% |
| Rule-Based | 0.81 | 3.2 | +9.8% |
| **RL-Gen (PPO)** | **0.89** | **4.3** | **+23.9%** |

### Linguistic Quality
- Grammar score: 0.89 (vs 0.93 real data)
- POS coherence: 0.91
- Morphological agreement: 0.87
- Lexical diversity: 0.61

### Acoustic Quality
- F0 continuity: 13.2 Hz (46.6% improvement over TTS-Splice)
- Duration naturalness: 1.4 Z-score
- PESQ score: 3.8 (vs 2.8 TTS-Splice, 4.2 real)

## Training Details

### Hardware Requirements
- **4× NVIDIA A100** (40GB each) for parallel rollouts
- **120 GPU-hours** total training time
- **~30 hours** wall-clock time

### Training Phases
1. **Exploration (epochs 1-30)**: High entropy bonus (c=0.05)
2. **Balanced (epochs 31-70)**: Standard entropy (c=0.01)
3. **Exploitation (epochs 71-100)**: Low entropy (c=0.001)

### Convergence
- PPO converges within 52 epochs
- Policy loss stabilizes after ~40 epochs
- Value loss continues declining through training

## Data Format

### Expected Input Format

Audio files:
```
data/audio/utterance1.wav
data/audio/utterance2.wav
...
```

Text files (space-separated token IDs):
```
data/text/utterance1.txt: "1234 5678 91011"
data/text/utterance2.txt: "1213 1415 1617"
```

Metadata (optional):
```python
{
    "language_sequence": [0, 0, 1, 1, 0],  # 0=Hindi, 1=Marathi
    "pos_tags": ["NOUN", "VERB", "ADJ"],
    "morphology": [{"Gender": "Masc"}, {"Gender": "Fem"}]
}
```

## Advanced Usage

### Custom Reward Tuning

```python
from src.rl import RewardConfig, MultiObjectiveReward

config = RewardConfig(
    lambda_grammar=0.35,
    lambda_prosody=0.35,
    lambda_distribution=0.20,
    lambda_diversity=0.10,
)

reward_fn = MultiObjectiveReward(config)

# Compute reward
reward = reward_fn.compute(
    perplexity=5.2,
    pos_coherence=0.9,
    morph_agreement=0.85,
    f0_std=12.0,
    duration_z_score=1.2,
    energy_gradient=0.8,
)
```

### Feature Extraction

```python
from src.utils import FeatureExtractor

extractor = FeatureExtractor(phonetic_vocab_size=100)

features = extractor.extract_all(
    prefix_embedding=embedding,
    current_language=0,  # 0=Hindi, 1=Marathi
    pos_tags=["NOUN", "VERB"],
    dependencies=["nsubj", "nmod"],
    morphology={"Gender": "Masc", "Number": "Sing"},
    phoneme_sequence=phoneme_ids,
    current_position=5,
    utterance_length=20,
)
```

### Evaluation

```python
from src.evaluation import EvaluationMetrics

metrics = EvaluationMetrics()

results = metrics.compute_all(
    generated_utterance={
        "tokens": [100, 200, 300],
        "pos_tags": ["NOUN", "VERB", "ADJ"],
        "f0": np.array([150, 155, 160]),
        "perplexity": 4.5,
    },
    reference_utterance={
        "valid_patterns": [("NOUN", "VERB"), ("VERB", "ADJ")],
    }
)

print(f"Grammar score: {results['grammar_score']}")
print(f"Diversity: {results['lexical_diversity']}")
```

## Citation

If you use this framework, please cite:

```bibtex
@article{palivela2025rl,
  title={Reinforcement Learning Framework for Linguistically-Plausible
         Code-Switched Speech Synthesis: A Multi-Objective Optimization Approach},
  author={Palivela, Hemant and Narvekar, Meera},
  year={2025}
}
```

## License

MIT License

## Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit pull request

## Support & Issues

- GitHub Issues: [Project Repository](https://github.com/hemantp88/rl-codeswitching-synthesis)
- Email: hemant.palivela@djsce.ac.in

## Acknowledgments

- VIT Research Grants Program (grant VIT/R&D/2023/CS-042)
- AI4Bharat team for MUCS corpus
- Bilingual annotators for evaluation support

---

**Version**: 3.4 December 2024
**Last Updated**: 2025-12-03
