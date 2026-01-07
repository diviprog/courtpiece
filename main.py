#!/usr/bin/env python3
"""
Court Piece RL - Main Entry Point

Usage:
    python main.py train --algorithm dqn
    python main.py train --algorithm ppo
    python main.py evaluate --model checkpoints/best_model.pt
    python main.py play --model checkpoints/best_model.pt
    python main.py visualize --replay logs/game_001.json
"""

import argparse
import sys
from pathlib import Path


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Court Piece RL - Train and evaluate RL agents for Court Piece"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train an agent")
    train_parser.add_argument(
        "--algorithm", "-a",
        choices=["dqn", "ppo"],
        default="dqn",
        help="RL algorithm to use (default: dqn)"
    )
    train_parser.add_argument(
        "--config", "-c",
        type=Path,
        default=Path("config/hyperparameters.yaml"),
        help="Path to hyperparameters config file"
    )
    train_parser.add_argument(
        "--resume", "-r",
        type=Path,
        help="Resume training from checkpoint"
    )
    train_parser.add_argument(
        "--seed", "-s",
        type=int,
        help="Random seed (overrides config)"
    )
    
    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate a trained agent")
    eval_parser.add_argument(
        "--model", "-m",
        type=Path,
        required=True,
        help="Path to trained model checkpoint"
    )
    eval_parser.add_argument(
        "--opponent", "-o",
        choices=["random", "rule_based", "self"],
        default="rule_based",
        help="Opponent type for evaluation"
    )
    eval_parser.add_argument(
        "--games", "-g",
        type=int,
        default=100,
        help="Number of games to play"
    )
    
    # Play command (interactive)
    play_parser = subparsers.add_parser("play", help="Play against a trained agent")
    play_parser.add_argument(
        "--model", "-m",
        type=Path,
        help="Path to trained model (uses rule-based if not specified)"
    )
    
    # Visualize command
    viz_parser = subparsers.add_parser("visualize", help="Visualize a game replay")
    viz_parser.add_argument(
        "--replay", "-r",
        type=Path,
        help="Path to game replay JSON file"
    )
    viz_parser.add_argument(
        "--live", "-l",
        action="store_true",
        help="Watch a live game between agents"
    )
    viz_parser.add_argument(
        "--model", "-m",
        type=Path,
        help="Model to use for live visualization"
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    if args.command is None:
        print("Please specify a command. Use --help for options.")
        sys.exit(1)
    
    if args.command == "train":
        print(f"Training with {args.algorithm.upper()}...")
        print(f"Config: {args.config}")
        # TODO: Implement training
        print("Training not yet implemented.")
        
    elif args.command == "evaluate":
        print(f"Evaluating model: {args.model}")
        print(f"Opponent: {args.opponent}")
        print(f"Games: {args.games}")
        # TODO: Implement evaluation
        print("Evaluation not yet implemented.")
        
    elif args.command == "play":
        print("Interactive play mode...")
        # TODO: Implement interactive play
        print("Interactive play not yet implemented.")
        
    elif args.command == "visualize":
        print("Visualization mode...")
        # TODO: Implement visualization
        print("Visualization not yet implemented.")


if __name__ == "__main__":
    main()

