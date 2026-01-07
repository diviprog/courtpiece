"""
Self-play training loop for Court Piece.

Trains agents by playing games against themselves or previous versions.
Supports multiple RL algorithms (DQN, PPO) and various training strategies.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from pathlib import Path
import time
import json

from courtpiece_rl.environment.game_state import GameState, Player, get_partnership
from courtpiece_rl.agents.base_agent import BaseAgent
from courtpiece_rl.agents.dqn_agent import DQNAgent
from courtpiece_rl.agents.random_agent import RandomAgent
from courtpiece_rl.agents.rule_based_agent import RuleBasedAgent
from courtpiece_rl.utils.cards import Suit


@dataclass
class TrainingConfig:
    """Configuration for self-play training."""
    # Training parameters
    total_episodes: int = 10000
    episodes_per_iteration: int = 100
    eval_frequency: int = 500
    checkpoint_frequency: int = 1000
    
    # Reward shaping
    trick_win_reward: float = 1.0
    trick_loss_reward: float = -1.0
    hand_win_reward: float = 10.0
    hand_loss_reward: float = -10.0
    partner_trick_bonus: float = 0.5
    
    # Training schedule
    warmup_episodes: int = 1000  # Random play for buffer filling
    opponent_type: str = "self"  # "self", "random", "rule_based", "mixed"
    
    # Paths
    log_dir: str = "logs"
    checkpoint_dir: str = "checkpoints"


@dataclass
class TrainingStats:
    """Statistics collected during training."""
    episode: int = 0
    wins: int = 0
    losses: int = 0
    total_reward: float = 0.0
    avg_tricks: float = 0.0
    epsilon: float = 1.0
    loss: float = 0.0
    
    # Rolling averages
    recent_wins: List[int] = field(default_factory=list)
    recent_rewards: List[float] = field(default_factory=list)
    
    def update(self, won: bool, reward: float, tricks: int, epsilon: float, loss: float):
        """Update statistics after an episode."""
        self.episode += 1
        self.wins += int(won)
        self.losses += int(not won)
        self.total_reward += reward
        self.epsilon = epsilon
        self.loss = loss
        
        # Keep rolling window of 100 games
        self.recent_wins.append(int(won))
        self.recent_rewards.append(reward)
        if len(self.recent_wins) > 100:
            self.recent_wins.pop(0)
            self.recent_rewards.pop(0)
    
    @property
    def win_rate(self) -> float:
        """Overall win rate."""
        total = self.wins + self.losses
        return self.wins / total if total > 0 else 0.0
    
    @property
    def recent_win_rate(self) -> float:
        """Win rate over last 100 games."""
        if not self.recent_wins:
            return 0.0
        return sum(self.recent_wins) / len(self.recent_wins)
    
    @property
    def recent_avg_reward(self) -> float:
        """Average reward over last 100 games."""
        if not self.recent_rewards:
            return 0.0
        return sum(self.recent_rewards) / len(self.recent_rewards)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            "episode": self.episode,
            "wins": self.wins,
            "losses": self.losses,
            "win_rate": self.win_rate,
            "recent_win_rate": self.recent_win_rate,
            "recent_avg_reward": self.recent_avg_reward,
            "epsilon": self.epsilon,
            "loss": self.loss,
        }


class SelfPlayTrainer:
    """
    Trains agents through self-play.
    
    Features:
    - Self-play against current or past versions
    - Mixed opponent pool (random, rule-based, self)
    - Curriculum learning support
    - Checkpoint management
    - Training statistics and logging
    """
    
    def __init__(
        self,
        agent: DQNAgent,
        config: TrainingConfig = None,
        seed: Optional[int] = None,
    ):
        """
        Initialize trainer.
        
        Args:
            agent: The agent to train
            config: Training configuration
            seed: Random seed
        """
        self.agent = agent
        self.config = config or TrainingConfig()
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        
        self.stats = TrainingStats()
        self.checkpoints: List[str] = []
        
        # Create directories
        Path(self.config.log_dir).mkdir(parents=True, exist_ok=True)
        Path(self.config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    def _get_opponents(self, episode: int) -> Dict[Player, BaseAgent]:
        """
        Get opponent agents for an episode.
        
        Returns dict mapping player positions to agents.
        The training agent is always NS (North-South partnership).
        """
        # Training agent plays as North and South
        opponents = {}
        
        if self.config.opponent_type == "self":
            # Self-play: clone of current agent
            opponents[Player.EAST] = self.agent
            opponents[Player.WEST] = self.agent
        elif self.config.opponent_type == "random":
            opponents[Player.EAST] = RandomAgent(seed=self._rng.integers(0, 2**31))
            opponents[Player.WEST] = RandomAgent(seed=self._rng.integers(0, 2**31))
        elif self.config.opponent_type == "rule_based":
            opponents[Player.EAST] = RuleBasedAgent()
            opponents[Player.WEST] = RuleBasedAgent()
        elif self.config.opponent_type == "mixed":
            # Mix of opponent types based on training progress
            progress = episode / self.config.total_episodes
            if progress < 0.3:
                # Early: mostly random
                opponents[Player.EAST] = RandomAgent(seed=self._rng.integers(0, 2**31))
                opponents[Player.WEST] = RandomAgent(seed=self._rng.integers(0, 2**31))
            elif progress < 0.6:
                # Mid: mix of random and rule-based
                opponents[Player.EAST] = RuleBasedAgent()
                opponents[Player.WEST] = RandomAgent(seed=self._rng.integers(0, 2**31))
            else:
                # Late: self-play
                opponents[Player.EAST] = self.agent
                opponents[Player.WEST] = self.agent
        else:
            raise ValueError(f"Unknown opponent type: {self.config.opponent_type}")
        
        return opponents
    
    def _play_episode(
        self,
        opponents: Dict[Player, BaseAgent],
        episode_seed: int,
    ) -> Tuple[bool, float, int]:
        """
        Play a single episode (game).
        
        Returns:
            Tuple of (won, total_reward, tricks_won)
        """
        game = GameState(dealer=Player.NORTH, seed=episode_seed)
        
        # Assign agents to players
        agents = {
            Player.NORTH: self.agent,
            Player.SOUTH: self.agent,
            **opponents
        }
        
        # Reset all agents
        for agent in agents.values():
            agent.reset()
        
        # Trump selection
        trump_selector = game.trump_selector
        trump = agents[trump_selector].select_trump(
            list(game.hands[trump_selector].cards)
        )
        game.select_trump(trump)
        
        # Track rewards for training
        episode_reward = 0.0
        ns_partnership = 0  # Training agent's partnership
        
        # Play game
        while not game.is_hand_complete:
            player = game.current_player
            obs = game.get_player_observation(player)
            agent = agents[player]
            
            # Select action
            card = agent.select_action(obs)
            
            # Play card
            trick_complete, winner = game.play_card(player, card)
            
            # Calculate reward
            reward = 0.0
            if trick_complete:
                winner_partnership = get_partnership(winner)
                if winner_partnership == ns_partnership:
                    reward = self.config.trick_win_reward
                    if player != winner:  # Partner won
                        reward += self.config.partner_trick_bonus
                else:
                    reward = self.config.trick_loss_reward
            
            # Store transition for training agent
            if player in [Player.NORTH, Player.SOUTH] and isinstance(agent, DQNAgent):
                next_obs = game.get_player_observation(player)
                agent.store_transition(reward, next_obs, game.is_hand_complete)
                episode_reward += reward
        
        # Terminal reward
        won = game.winning_partnership == ns_partnership
        if won:
            episode_reward += self.config.hand_win_reward
        else:
            episode_reward += self.config.hand_loss_reward
        
        return won, episode_reward, game.tricks_won[ns_partnership]
    
    def train(
        self,
        callback=None,
        verbose: bool = True,
    ) -> TrainingStats:
        """
        Run the training loop.
        
        Args:
            callback: Optional callback(stats) called each episode
            verbose: Print progress
            
        Returns:
            Final training statistics
        """
        start_time = time.time()
        
        for episode in range(1, self.config.total_episodes + 1):
            # Get opponents for this episode
            opponents = self._get_opponents(episode)
            
            # Set training mode
            self.agent.set_training(True)
            
            # Play episode
            episode_seed = self._rng.integers(0, 2**31)
            won, reward, tricks = self._play_episode(opponents, episode_seed)
            
            # Train
            loss = self.agent.train_step() or 0.0
            
            # Decay exploration
            self.agent.decay_epsilon()
            
            # Update stats
            self.stats.update(won, reward, tricks, self.agent.epsilon, loss)
            
            # Callback
            if callback:
                callback(self.stats)
            
            # Logging
            if verbose and episode % 100 == 0:
                elapsed = time.time() - start_time
                eps_per_sec = episode / elapsed
                print(f"Episode {episode}/{self.config.total_episodes} | "
                      f"Win Rate: {self.stats.recent_win_rate:.1%} | "
                      f"Reward: {self.stats.recent_avg_reward:.2f} | "
                      f"ε: {self.agent.epsilon:.3f} | "
                      f"Loss: {loss:.4f} | "
                      f"{eps_per_sec:.1f} eps/s")
            
            # Evaluation
            if episode % self.config.eval_frequency == 0:
                eval_stats = self.evaluate(num_games=50)
                if verbose:
                    print(f"  Eval vs Random: {eval_stats['vs_random']:.1%} | "
                          f"vs Rule-based: {eval_stats['vs_rule_based']:.1%}")
            
            # Checkpoint
            if episode % self.config.checkpoint_frequency == 0:
                checkpoint_path = Path(self.config.checkpoint_dir) / f"checkpoint_{episode}.pt"
                self.agent.save(str(checkpoint_path))
                self.checkpoints.append(str(checkpoint_path))
                if verbose:
                    print(f"  Saved checkpoint: {checkpoint_path}")
        
        # Final save
        final_path = Path(self.config.checkpoint_dir) / "final_model.pt"
        self.agent.save(str(final_path))
        
        return self.stats
    
    def evaluate(
        self,
        num_games: int = 100,
    ) -> Dict[str, float]:
        """
        Evaluate agent against baselines.
        
        Returns:
            Dict with win rates against each opponent type
        """
        self.agent.set_training(False)
        results = {}
        
        for opponent_name, opponent_class in [
            ("vs_random", RandomAgent),
            ("vs_rule_based", RuleBasedAgent),
        ]:
            wins = 0
            for seed in range(num_games):
                opponents = {
                    Player.EAST: opponent_class(seed=seed) if opponent_name == "vs_random" else opponent_class(),
                    Player.WEST: opponent_class(seed=seed + 1000) if opponent_name == "vs_random" else opponent_class(),
                }
                
                won, _, _ = self._play_episode(opponents, seed)
                wins += int(won)
            
            results[opponent_name] = wins / num_games
        
        self.agent.set_training(True)
        return results

