"""
DQN Agent for Court Piece.

Implements Deep Q-Network with:
- Experience replay
- Target network
- Epsilon-greedy exploration
- Action masking for legal moves
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

from courtpiece_rl.agents.base_agent import BaseAgent
from courtpiece_rl.models.dqn_network import DQNNetwork, create_state_tensor, create_action_mask
from courtpiece_rl.training.replay_buffer import ReplayBuffer
from courtpiece_rl.utils.cards import Card, Suit


class DQNAgent(BaseAgent):
    """
    DQN Agent for playing Court Piece.
    
    Uses a neural network to estimate Q-values for each action,
    with experience replay and a target network for stable learning.
    """
    
    def __init__(
        self,
        name: str = "DQNAgent",
        hidden_layers: List[int] = [256, 256, 128],
        learning_rate: float = 1e-4,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        buffer_size: int = 50000,
        batch_size: int = 64,
        target_update_freq: int = 1000,
        device: str = "auto",
        dueling: bool = False,
        double_dqn: bool = True,
    ):
        """
        Initialize DQN agent.
        
        Args:
            name: Agent name
            hidden_layers: Hidden layer sizes
            learning_rate: Optimizer learning rate
            gamma: Discount factor
            epsilon_start: Initial exploration rate
            epsilon_end: Final exploration rate
            epsilon_decay: Epsilon decay per episode
            buffer_size: Replay buffer capacity
            batch_size: Training batch size
            target_update_freq: Steps between target network updates
            device: Compute device ("auto", "cpu", "cuda", "cuda:0", etc.)
            dueling: Use dueling DQN architecture
            double_dqn: Use double DQN for action selection
        """
        super().__init__(name=name)
        
        # Hyperparameters
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.double_dqn = double_dqn
        
        # Device setup
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # Networks
        self.policy_net = DQNNetwork(
            hidden_layers=hidden_layers,
            dueling=dueling
        ).to(self.device)
        
        self.target_net = DQNNetwork(
            hidden_layers=hidden_layers,
            dueling=dueling
        ).to(self.device)
        
        # Copy weights to target network
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(capacity=buffer_size)
        
        # Training state
        self.steps = 0
        self.training = True
        
        # For tracking current episode
        self._last_state = None
        self._last_action = None
        self._last_action_mask = None
    
    def select_action(self, observation: Dict[str, Any]) -> Card:
        """
        Select action using epsilon-greedy policy.
        
        Args:
            observation: Environment observation
            
        Returns:
            Card to play
        """
        state = create_state_tensor(observation, self.device)
        action_mask = create_action_mask(observation, self.device)
        
        # Get action from network
        action_idx, _ = self.policy_net.get_action(
            state, action_mask,
            epsilon=self.epsilon if self.training else 0.0
        )
        
        # Store for experience collection
        self._last_state = state.detach().cpu().squeeze().numpy()
        self._last_action = action_idx
        self._last_action_mask = action_mask.detach().cpu().squeeze().numpy()
        
        return Card.from_index(action_idx)
    
    def select_trump(self, hand: List[Card]) -> Suit:
        """
        Select trump suit.
        
        Uses a simple heuristic: choose the suit with most cards,
        with bonus for high cards. Could be learned but keeping simple.
        """
        from collections import defaultdict
        from courtpiece_rl.utils.cards import Rank
        
        suit_scores = defaultdict(float)
        for card in hand:
            suit_scores[card.suit] += 1.0
            if card.rank == Rank.ACE:
                suit_scores[card.suit] += 2.0
            elif card.rank == Rank.KING:
                suit_scores[card.suit] += 1.5
            elif card.rank == Rank.QUEEN:
                suit_scores[card.suit] += 1.0
        
        return max(suit_scores.keys(), key=lambda s: suit_scores[s])
    
    def store_transition(
        self,
        reward: float,
        next_observation: Dict[str, Any],
        done: bool,
    ) -> None:
        """
        Store a transition in the replay buffer.
        
        Call this after receiving reward from environment.
        
        Args:
            reward: Reward received
            next_observation: Next state observation
            done: Whether episode ended
        """
        if self._last_state is None:
            return
        
        next_state = create_state_tensor(next_observation, self.device)
        next_action_mask = create_action_mask(next_observation, self.device)
        
        self.replay_buffer.push(
            state=self._last_state,
            action=self._last_action,
            reward=reward,
            next_state=next_state.detach().cpu().squeeze().numpy(),
            done=done,
            action_mask=self._last_action_mask,
            next_action_mask=next_action_mask.detach().cpu().squeeze().numpy(),
        )
        
        if done:
            self._last_state = None
            self._last_action = None
            self._last_action_mask = None
    
    def train_step(self) -> Optional[float]:
        """
        Perform one training step.
        
        Returns:
            Loss value if training occurred, None otherwise
        """
        if not self.replay_buffer.is_ready(self.batch_size):
            return None
        
        # Sample batch
        (states, actions, rewards, next_states, dones,
         action_masks, next_action_masks) = self.replay_buffer.sample(self.batch_size)
        
        # Move to device
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        action_masks = action_masks.to(self.device)
        next_action_masks = next_action_masks.to(self.device)
        
        # Compute Q values
        q_values = self.policy_net(states, action_masks)
        q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Compute target Q values
        with torch.no_grad():
            if self.double_dqn:
                # Double DQN: use policy net to select action, target net to evaluate
                next_q_values_policy = self.policy_net(next_states, next_action_masks)
                next_actions = next_q_values_policy.argmax(dim=1, keepdim=True)
                next_q_values = self.target_net(next_states, next_action_masks)
                next_q_values = next_q_values.gather(1, next_actions).squeeze(1)
            else:
                # Standard DQN
                next_q_values = self.target_net(next_states, next_action_masks)
                next_q_values = next_q_values.max(dim=1)[0]
            
            # Handle -inf values (no legal actions)
            next_q_values = torch.where(
                torch.isinf(next_q_values),
                torch.zeros_like(next_q_values),
                next_q_values
            )
            
            targets = rewards + (1 - dones) * self.gamma * next_q_values
        
        # Compute loss
        loss = nn.SmoothL1Loss()(q_values, targets)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()
        
        # Update target network
        self.steps += 1
        if self.steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        
        return loss.item()
    
    def decay_epsilon(self) -> None:
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
    
    def reset(self) -> None:
        """Reset episode state."""
        self._last_state = None
        self._last_action = None
        self._last_action_mask = None
    
    def set_training(self, training: bool) -> None:
        """Set training mode."""
        self.training = training
        if training:
            self.policy_net.train()
        else:
            self.policy_net.eval()
    
    def save(self, path: str) -> None:
        """
        Save agent to file.
        
        Args:
            path: Save path
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps': self.steps,
        }, path)
    
    def load(self, path: str) -> None:
        """
        Load agent from file.
        
        Args:
            path: Load path
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.steps = checkpoint['steps']
    
    def get_stats(self) -> Dict[str, Any]:
        """Get training statistics."""
        return {
            'epsilon': self.epsilon,
            'steps': self.steps,
            'buffer_size': len(self.replay_buffer),
            'device': str(self.device),
        }

