# Court Piece RL 🃏

A reinforcement learning system for training bots to play **Court Piece** (also known as Coat Piece, Hokm, or Rung), a popular trick-taking card game.

## Overview

This project implements:
- Complete Court Piece game engine with all rules
- Gymnasium-compatible RL environment
- Deep Q-Network (DQN) agent with experience replay
- Rule-based baseline agent for comparison
- Web interface for playing against trained bots
- Self-play training framework

## Game Rules

Court Piece is a trick-taking card game for 4 players in 2 partnerships (North-South vs East-West):

1. **Setup**: Standard 52-card deck, each player gets 13 cards
2. **Trump Selection**: Trump selector receives 5 cards first and chooses trump suit
3. **Gameplay**: Players must follow suit if possible; highest card of led suit wins unless trumped
4. **Winning**: First partnership to win 7 tricks wins the hand

## Installation

```bash
# Clone the repository
git clone https://github.com/diviprog/courtpiece.git
cd courtpiece

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .
```

## Usage

### Play Against Bot (Web Interface)

```bash
python -m courtpiece_rl.web.app
```

Then open:
- **http://localhost:5000/play** - Play against the bot
- **http://localhost:5000** - Watch random agents play (rule verification)

### Train a DQN Agent

```bash
# Basic training
python -m courtpiece_rl.training.train --episodes 5000

# With GPU and mixed opponents
CUDA_VISIBLE_DEVICES=0 python -m courtpiece_rl.training.train \
    --episodes 10000 \
    --opponent mixed
```

### Evaluate Agent

```bash
python main.py --mode evaluate --model checkpoints/final_model.pt
```

## Project Structure

```
courtpiece/
├── courtpiece_rl/
│   ├── agents/          # Agent implementations (DQN, rule-based, random)
│   ├── environment/     # Game state and Gymnasium environment
│   ├── models/          # Neural network architectures
│   ├── training/        # Training loops and replay buffer
│   ├── evaluation/      # Evaluation framework
│   ├── utils/           # Card utilities and helpers
│   └── web/             # Flask web interface
├── tests/               # Unit tests
├── checkpoints/         # Saved model weights
└── config/              # Hyperparameter configurations
```

## Training Results

After 5000 episodes of DQN training:
- **vs Random Agent**: ~50-60% win rate
- **vs Rule-based Agent**: ~15-20% win rate

The rule-based agent uses hand-crafted heuristics and remains challenging to beat.

## Technical Details

### State Representation
- One-hot encoded cards (52 dimensions per location)
- Trump suit encoding
- Trick history
- Player position

### DQN Architecture
- Input: 416-dimensional state vector
- Hidden layers: 256 → 256 → 128
- Output: 52 Q-values (one per card)
- Action masking for legal moves only

### Training Features
- Experience replay buffer (50,000 transitions)
- Target network with periodic updates
- Double DQN for stable learning
- Epsilon-greedy exploration (1.0 → 0.05)

## Running Tests

```bash
pytest tests/ -v
```

## Future Improvements

- [ ] PPO implementation for more stable training
- [ ] Partnership coordination through communication
- [ ] Multi-GPU training
- [ ] Tournament evaluation system
- [ ] Improved reward shaping

## Requirements

- Python 3.10+
- PyTorch 2.0+
- Flask
- NumPy
- Gymnasium

## License

MIT License

## Acknowledgments

Built as a reinforcement learning project to explore multi-agent cooperation in trick-taking card games.

