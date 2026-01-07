"""
Experience Replay Buffer for DQN training.

Stores transitions (state, action, reward, next_state, done) and
provides efficient sampling for batch training.
"""

import numpy as np
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple, Optional
import random
import torch


@dataclass
class Transition:
    """A single transition in the replay buffer."""
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    action_mask: np.ndarray
    next_action_mask: np.ndarray


class ReplayBuffer:
    """
    Circular replay buffer for experience replay.
    
    Stores transitions and provides random sampling for training.
    Uses numpy arrays for memory efficiency.
    """
    
    def __init__(self, capacity: int = 50000, seed: Optional[int] = None):
        """
        Initialize replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store
            seed: Random seed for sampling
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self._rng = random.Random(seed)
    
    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        action_mask: np.ndarray,
        next_action_mask: np.ndarray,
    ) -> None:
        """
        Add a transition to the buffer.
        
        Args:
            state: Current state
            action: Action taken (card index)
            reward: Reward received
            next_state: Next state
            done: Whether episode ended
            action_mask: Legal actions at current state
            next_action_mask: Legal actions at next state
        """
        transition = Transition(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
            action_mask=action_mask,
            next_action_mask=next_action_mask,
        )
        self.buffer.append(transition)
    
    def sample(self, batch_size: int) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        """
        Sample a batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            Tuple of tensors: (states, actions, rewards, 
                              next_states, dones, action_masks, next_action_masks)
        """
        if len(self.buffer) < batch_size:
            batch_size = len(self.buffer)
        
        transitions = self._rng.sample(list(self.buffer), batch_size)
        
        # Stack into batched tensors
        states = torch.FloatTensor(np.stack([t.state for t in transitions]))
        actions = torch.LongTensor([t.action for t in transitions])
        rewards = torch.FloatTensor([t.reward for t in transitions])
        next_states = torch.FloatTensor(np.stack([t.next_state for t in transitions]))
        dones = torch.FloatTensor([t.done for t in transitions])
        action_masks = torch.FloatTensor(np.stack([t.action_mask for t in transitions]))
        next_action_masks = torch.FloatTensor(np.stack([t.next_action_mask for t in transitions]))
        
        return (states, actions, rewards, next_states, dones, 
                action_masks, next_action_masks)
    
    def __len__(self) -> int:
        """Return current buffer size."""
        return len(self.buffer)
    
    def is_ready(self, batch_size: int) -> bool:
        """Check if buffer has enough samples for training."""
        return len(self.buffer) >= batch_size


class PrioritizedReplayBuffer(ReplayBuffer):
    """
    Prioritized Experience Replay buffer.
    
    Samples transitions with probability proportional to their TD error,
    focusing learning on surprising transitions.
    """
    
    def __init__(
        self,
        capacity: int = 50000,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_frames: int = 100000,
        seed: Optional[int] = None,
    ):
        """
        Initialize prioritized replay buffer.
        
        Args:
            capacity: Maximum buffer size
            alpha: Priority exponent (0 = uniform, 1 = full priority)
            beta_start: Initial importance sampling correction
            beta_frames: Frames over which to anneal beta to 1
            seed: Random seed
        """
        super().__init__(capacity, seed)
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.frame = 0
        
        self.priorities = deque(maxlen=capacity)
        self.max_priority = 1.0
    
    def push(self, *args, **kwargs) -> None:
        """Add transition with max priority."""
        super().push(*args, **kwargs)
        self.priorities.append(self.max_priority)
    
    def sample(self, batch_size: int) -> Tuple:
        """Sample with prioritization."""
        if len(self.buffer) < batch_size:
            batch_size = len(self.buffer)
        
        # Calculate sampling probabilities
        priorities = np.array(self.priorities)
        probs = priorities ** self.alpha
        probs /= probs.sum()
        
        # Sample indices
        indices = np.random.choice(len(self.buffer), batch_size, p=probs, replace=False)
        
        # Calculate importance sampling weights
        self.frame += 1
        beta = min(1.0, self.beta_start + self.frame * (1.0 - self.beta_start) / self.beta_frames)
        
        weights = (len(self.buffer) * probs[indices]) ** (-beta)
        weights /= weights.max()
        weights = torch.FloatTensor(weights)
        
        # Get transitions
        transitions = [self.buffer[i] for i in indices]
        
        states = torch.FloatTensor(np.stack([t.state for t in transitions]))
        actions = torch.LongTensor([t.action for t in transitions])
        rewards = torch.FloatTensor([t.reward for t in transitions])
        next_states = torch.FloatTensor(np.stack([t.next_state for t in transitions]))
        dones = torch.FloatTensor([t.done for t in transitions])
        action_masks = torch.FloatTensor(np.stack([t.action_mask for t in transitions]))
        next_action_masks = torch.FloatTensor(np.stack([t.next_action_mask for t in transitions]))
        
        return (states, actions, rewards, next_states, dones,
                action_masks, next_action_masks, weights, indices)
    
    def update_priorities(self, indices: List[int], td_errors: np.ndarray) -> None:
        """Update priorities based on TD errors."""
        for idx, td_error in zip(indices, td_errors):
            priority = abs(td_error) + 1e-6
            self.priorities[idx] = priority
            self.max_priority = max(self.max_priority, priority)

