"""
DQN Neural Network Architecture for Court Piece.

The network takes a state observation and outputs Q-values for each
possible action (52 cards). Illegal actions are masked with -inf.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple
import numpy as np


class DQNNetwork(nn.Module):
    """
    Deep Q-Network for Court Piece.
    
    Architecture:
    - Input: State vector (~200 dimensions)
    - Hidden layers: [256, 256, 128] with ReLU + optional dropout
    - Output: Q-values for 52 actions
    
    Features:
    - Action masking for illegal moves
    - Dueling architecture option (separate value and advantage streams)
    """
    
    # State dimensions
    HAND_DIM = 52           # One-hot cards in hand
    TRUMP_DIM = 4           # One-hot trump suit
    CARDS_PLAYED_DIM = 52   # One-hot cards already played
    CURRENT_TRICK_DIM = 4 * 52  # Up to 4 cards in current trick
    TRICKS_WON_DIM = 2      # Normalized trick counts
    POSITION_DIM = 4        # One-hot position relative to leader
    IS_LEADER_DIM = 1       # Whether we lead this trick
    
    TOTAL_STATE_DIM = (HAND_DIM + TRUMP_DIM + CARDS_PLAYED_DIM + 
                       CURRENT_TRICK_DIM + TRICKS_WON_DIM + 
                       POSITION_DIM + IS_LEADER_DIM)  # = 323
    
    ACTION_DIM = 52  # 52 possible cards
    
    def __init__(
        self,
        hidden_layers: List[int] = [256, 256, 128],
        dropout: float = 0.0,
        dueling: bool = False,
    ):
        """
        Initialize DQN network.
        
        Args:
            hidden_layers: List of hidden layer sizes
            dropout: Dropout probability (0 = no dropout)
            dueling: Use dueling architecture
        """
        super().__init__()
        
        self.dueling = dueling
        self.hidden_layers = hidden_layers
        
        # Build feature extractor
        layers = []
        input_dim = self.TOTAL_STATE_DIM
        
        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            input_dim = hidden_dim
        
        self.feature_extractor = nn.Sequential(*layers)
        
        if dueling:
            # Dueling DQN: separate value and advantage streams
            self.value_stream = nn.Sequential(
                nn.Linear(hidden_layers[-1], 64),
                nn.ReLU(),
                nn.Linear(64, 1)
            )
            self.advantage_stream = nn.Sequential(
                nn.Linear(hidden_layers[-1], 64),
                nn.ReLU(),
                nn.Linear(64, self.ACTION_DIM)
            )
        else:
            # Standard DQN
            self.output_layer = nn.Linear(hidden_layers[-1], self.ACTION_DIM)
    
    def forward(
        self, 
        state: torch.Tensor, 
        action_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            state: State tensor of shape (batch, state_dim)
            action_mask: Binary mask of legal actions (batch, 52)
                        1 = legal, 0 = illegal
        
        Returns:
            Q-values of shape (batch, 52), illegal actions masked with -inf
        """
        features = self.feature_extractor(state)
        
        if self.dueling:
            value = self.value_stream(features)
            advantage = self.advantage_stream(features)
            # Q = V + (A - mean(A))
            q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        else:
            q_values = self.output_layer(features)
        
        # Apply action mask
        if action_mask is not None:
            # Set illegal actions to -inf so they're never selected
            q_values = q_values.masked_fill(action_mask == 0, float('-inf'))
        
        return q_values
    
    def get_action(
        self,
        state: torch.Tensor,
        action_mask: torch.Tensor,
        epsilon: float = 0.0
    ) -> Tuple[int, float]:
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state: State tensor (1, state_dim)
            action_mask: Legal action mask (1, 52)
            epsilon: Exploration probability
            
        Returns:
            Tuple of (action_index, q_value)
        """
        with torch.no_grad():
            q_values = self.forward(state, action_mask)
            
            if np.random.random() < epsilon:
                # Random legal action
                legal_actions = torch.where(action_mask[0] == 1)[0]
                action = legal_actions[torch.randint(len(legal_actions), (1,))].item()
                q_value = q_values[0, action].item()
            else:
                # Greedy action
                action = q_values.argmax(dim=1).item()
                q_value = q_values[0, action].item()
        
        return action, q_value


def create_state_tensor(observation: dict, device: torch.device = None) -> torch.Tensor:
    """
    Convert observation dict to state tensor.
    
    Handles both Gymnasium-style observations (numpy arrays) and 
    game state observations (Card objects).
    
    Args:
        observation: Dict from environment observation
        device: Torch device
        
    Returns:
        State tensor of shape (1, state_dim)
    """
    from courtpiece_rl.utils.cards import Card, Suit, one_hot_encode_cards, one_hot_encode_suit
    
    if device is None:
        device = torch.device("cpu")
    
    # Handle hand - could be numpy array or list of Cards
    hand = observation.get("hand", [])
    if isinstance(hand, np.ndarray):
        hand_encoded = hand.flatten()
    elif hand and isinstance(hand[0], Card):
        hand_encoded = np.array(one_hot_encode_cards(hand), dtype=np.float32)
    else:
        hand_encoded = np.zeros(52, dtype=np.float32)
    
    # Handle trump suit - could be numpy array or Suit enum
    trump = observation.get("trump_suit")
    if isinstance(trump, np.ndarray):
        trump_encoded = trump.flatten()
    elif isinstance(trump, Suit):
        trump_encoded = np.array(one_hot_encode_suit(trump), dtype=np.float32)
    else:
        trump_encoded = np.zeros(4, dtype=np.float32)
    
    # Cards played - could be numpy array or set of Cards
    cards_played = observation.get("cards_played", set())
    if isinstance(cards_played, np.ndarray):
        cards_played_encoded = cards_played.flatten()
    elif cards_played and hasattr(cards_played, '__iter__'):
        played_list = list(cards_played) if isinstance(cards_played, set) else cards_played
        if played_list and isinstance(played_list[0], Card):
            cards_played_encoded = np.array(one_hot_encode_cards(played_list), dtype=np.float32)
        else:
            cards_played_encoded = np.zeros(52, dtype=np.float32)
    else:
        cards_played_encoded = np.zeros(52, dtype=np.float32)
    
    # Current trick - encode up to 4 cards
    current_trick_encoded = np.zeros(4 * 52, dtype=np.float32)
    current_trick = observation.get("current_trick")
    if current_trick is not None:
        if isinstance(current_trick, np.ndarray):
            current_trick_encoded = current_trick.flatten()
        elif isinstance(current_trick, dict) and "cards" in current_trick:
            for i, (player, card) in enumerate(current_trick["cards"]):
                if isinstance(card, Card):
                    current_trick_encoded[i * 52 + card.index] = 1
    
    # Tricks won
    tricks_won = observation.get("tricks_won", [0, 0])
    if isinstance(tricks_won, np.ndarray):
        tricks_encoded = tricks_won.flatten()[:2]
    else:
        tricks_encoded = np.array(tricks_won[:2], dtype=np.float32) / 13.0  # Normalize
    
    # Is leader
    is_leader = observation.get("is_leader", 0)
    if isinstance(is_leader, np.ndarray):
        is_leader_encoded = is_leader.flatten()[:1]
    else:
        is_leader_encoded = np.array([int(bool(is_leader))], dtype=np.float32)
    
    # Position encoding (placeholder)
    position = np.zeros(4, dtype=np.float32)
    
    # Concatenate all features
    state = np.concatenate([
        hand_encoded,
        trump_encoded,
        cards_played_encoded,
        current_trick_encoded,
        tricks_encoded,
        position,
        is_leader_encoded,
    ])
    
    return torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)


def create_action_mask(observation: dict, device: torch.device = None) -> torch.Tensor:
    """
    Create action mask from observation.
    
    Handles both numpy arrays and lists of Card objects.
    
    Args:
        observation: Dict with legal_action_mask or legal_actions
        device: Torch device
        
    Returns:
        Mask tensor of shape (1, 52)
    """
    from courtpiece_rl.utils.cards import Card
    
    if device is None:
        device = torch.device("cpu")
    
    # Try legal_action_mask first (Gymnasium format)
    mask = observation.get("legal_action_mask")
    if mask is not None and isinstance(mask, np.ndarray):
        return torch.tensor(mask, dtype=torch.float32).unsqueeze(0).to(device)
    
    # Fall back to legal_actions (game state format)
    legal_actions = observation.get("legal_actions", [])
    mask = np.zeros(52, dtype=np.float32)
    
    for action in legal_actions:
        if isinstance(action, Card):
            mask[action.index] = 1
        elif isinstance(action, int):
            mask[action] = 1
    
    return torch.tensor(mask, dtype=torch.float32).unsqueeze(0).to(device)

