#!/bin/bash
# Setup script for Court Piece RL on scai4 server
# Run this on the server after cloning/copying the project

set -e  # Exit on error

echo "=========================================="
echo "Court Piece RL - Server Setup"
echo "=========================================="

# Check GPUs
echo ""
echo "Checking GPUs..."
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

# Create conda environment
echo ""
echo "Setting up conda environment..."

# Check if conda is available
if command -v conda &> /dev/null; then
    echo "Conda found!"
else
    echo "Conda not found. Trying to load module..."
    module load anaconda3 2>/dev/null || module load conda 2>/dev/null || true
fi

# Create environment
ENV_NAME="courtpiece"
if conda env list | grep -q "^$ENV_NAME "; then
    echo "Environment '$ENV_NAME' already exists. Activating..."
else
    echo "Creating new conda environment '$ENV_NAME'..."
    conda create -n $ENV_NAME python=3.10 -y
fi

# Activate environment
echo "Activating environment..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate $ENV_NAME

# Install PyTorch with CUDA
echo ""
echo "Installing PyTorch with CUDA support..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
echo ""
echo "Installing project dependencies..."
pip install numpy gymnasium pettingzoo pyyaml tqdm matplotlib wandb flask pytest

# Install project in development mode
echo ""
echo "Installing courtpiece_rl package..."
pip install -e .

# Verify installation
echo ""
echo "Verifying installation..."
python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA device: {torch.cuda.get_device_name(0)}')
    print(f'Number of GPUs: {torch.cuda.device_count()}')

import numpy as np
print(f'NumPy version: {np.__version__}')

# Test our modules
from courtpiece_rl.utils.cards import Card, Suit
from courtpiece_rl.environment.game_state import GameState
from courtpiece_rl.agents.dqn_agent import DQNAgent
print('All imports successful!')
"

echo ""
echo "=========================================="
echo "Setup complete! Run tests with:"
echo "  pytest tests/ -v"
echo ""
echo "Start training with:"
echo "  python -m courtpiece_rl.training.train"
echo "=========================================="

