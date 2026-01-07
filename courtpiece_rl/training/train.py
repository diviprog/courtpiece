#!/usr/bin/env python3
"""
Main training script for Court Piece RL.

Usage:
    python -m courtpiece_rl.training.train --algorithm dqn --episodes 10000
    python -m courtpiece_rl.training.train --algorithm dqn --episodes 1000 --eval-only
"""

import argparse
import torch
import numpy as np
from pathlib import Path
import time
import json

from courtpiece_rl.agents.dqn_agent import DQNAgent
from courtpiece_rl.agents.random_agent import RandomAgent
from courtpiece_rl.agents.rule_based_agent import RuleBasedAgent
from courtpiece_rl.training.self_play import SelfPlayTrainer, TrainingConfig
from courtpiece_rl.evaluation.evaluator import Evaluator, quick_evaluate


def parse_args():
    parser = argparse.ArgumentParser(description="Train Court Piece RL agents")
    
    parser.add_argument("--algorithm", "-a", choices=["dqn", "ppo"], default="dqn",
                       help="RL algorithm to use")
    parser.add_argument("--episodes", "-e", type=int, default=10000,
                       help="Number of training episodes")
    parser.add_argument("--eval-frequency", type=int, default=500,
                       help="Evaluate every N episodes")
    parser.add_argument("--checkpoint-frequency", type=int, default=1000,
                       help="Save checkpoint every N episodes")
    parser.add_argument("--opponent", choices=["self", "random", "rule_based", "mixed"],
                       default="mixed", help="Opponent type for training")
    parser.add_argument("--device", default="auto",
                       help="Device to use (auto, cpu, cuda, cuda:0, etc.)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--resume", type=str, default=None,
                       help="Resume from checkpoint")
    parser.add_argument("--eval-only", action="store_true",
                       help="Only run evaluation, no training")
    parser.add_argument("--log-dir", default="logs",
                       help="Directory for logs")
    parser.add_argument("--checkpoint-dir", default="checkpoints",
                       help="Directory for checkpoints")
    
    # DQN specific
    parser.add_argument("--lr", type=float, default=1e-4,
                       help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=64,
                       help="Batch size for training")
    parser.add_argument("--buffer-size", type=int, default=50000,
                       help="Replay buffer size")
    parser.add_argument("--epsilon-start", type=float, default=1.0,
                       help="Initial exploration rate")
    parser.add_argument("--epsilon-end", type=float, default=0.05,
                       help="Final exploration rate")
    parser.add_argument("--gamma", type=float, default=0.99,
                       help="Discount factor")
    parser.add_argument("--target-update", type=int, default=1000,
                       help="Target network update frequency")
    parser.add_argument("--dueling", action="store_true",
                       help="Use dueling DQN architecture")
    parser.add_argument("--double", action="store_true", default=True,
                       help="Use double DQN")
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    # Device setup
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    
    print("=" * 60)
    print("Court Piece RL Training")
    print("=" * 60)
    print(f"Algorithm: {args.algorithm.upper()}")
    print(f"Device: {device}")
    print(f"Episodes: {args.episodes}")
    print(f"Opponent: {args.opponent}")
    print(f"Seed: {args.seed}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print("=" * 60)
    
    # Create agent
    if args.algorithm == "dqn":
        agent = DQNAgent(
            name="DQN_Agent",
            learning_rate=args.lr,
            gamma=args.gamma,
            epsilon_start=args.epsilon_start,
            epsilon_end=args.epsilon_end,
            buffer_size=args.buffer_size,
            batch_size=args.batch_size,
            target_update_freq=args.target_update,
            device=device,
            dueling=args.dueling,
            double_dqn=args.double,
        )
    else:
        raise NotImplementedError(f"Algorithm {args.algorithm} not yet implemented")
    
    # Resume from checkpoint if specified
    if args.resume:
        print(f"Resuming from: {args.resume}")
        agent.load(args.resume)
    
    # Evaluation only mode
    if args.eval_only:
        print("\nRunning evaluation only...")
        results = quick_evaluate(agent, num_games=100, seed=args.seed)
        print("\nEvaluation Results:")
        print(f"  vs Random:     {results['vs_random']:.1%} win rate")
        print(f"  vs Rule-based: {results['vs_rule_based']:.1%} win rate")
        return
    
    # Training configuration
    config = TrainingConfig(
        total_episodes=args.episodes,
        eval_frequency=args.eval_frequency,
        checkpoint_frequency=args.checkpoint_frequency,
        opponent_type=args.opponent,
        log_dir=args.log_dir,
        checkpoint_dir=args.checkpoint_dir,
    )
    
    # Create trainer
    trainer = SelfPlayTrainer(agent, config, seed=args.seed)
    
    # Train
    print("\nStarting training...")
    start_time = time.time()
    
    try:
        stats = trainer.train(verbose=True)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        stats = trainer.stats
    
    elapsed = time.time() - start_time
    
    # Final evaluation
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Total time: {elapsed/60:.1f} minutes")
    print(f"Episodes: {stats.episode}")
    print(f"Final win rate: {stats.recent_win_rate:.1%}")
    print(f"Final epsilon: {agent.epsilon:.3f}")
    
    # Evaluate against baselines
    print("\nFinal Evaluation (100 games each):")
    results = quick_evaluate(agent, num_games=100, seed=args.seed + 1000)
    print(f"  vs Random:     {results['vs_random']:.1%} win rate")
    print(f"  vs Rule-based: {results['vs_rule_based']:.1%} win rate")
    
    # Save final model
    final_path = Path(args.checkpoint_dir) / "final_model.pt"
    agent.save(str(final_path))
    print(f"\nFinal model saved to: {final_path}")
    
    # Save training stats
    stats_path = Path(args.log_dir) / "training_stats.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_path, 'w') as f:
        json.dump({
            "final_stats": stats.to_dict(),
            "eval_results": results,
            "config": {
                "algorithm": args.algorithm,
                "episodes": args.episodes,
                "lr": args.lr,
                "gamma": args.gamma,
                "device": device,
            }
        }, f, indent=2)
    print(f"Training stats saved to: {stats_path}")


if __name__ == "__main__":
    main()

