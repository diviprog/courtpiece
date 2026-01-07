"""
Base agent interface for Court Piece.

All agents must implement this interface to be compatible with
the training and evaluation framework.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import numpy as np

from courtpiece_rl.utils.cards import Card, Suit


class BaseAgent(ABC):
    """
    Abstract base class for Court Piece agents.
    
    Agents receive observations and must return actions (cards to play).
    The observation format matches what GameState.get_player_observation() returns.
    """
    
    def __init__(self, name: str = "BaseAgent"):
        """
        Initialize the agent.
        
        Args:
            name: Human-readable name for this agent
        """
        self.name = name
    
    @abstractmethod
    def select_action(self, observation: Dict[str, Any]) -> Card:
        """
        Select a card to play given the current observation.
        
        Args:
            observation: Dict containing:
                - hand: List of Card objects in agent's hand
                - trump_suit: The trump Suit (or None)
                - legal_actions: List of legal Card objects to play
                - current_trick: Dict with leader and cards played so far
                - tricks_won: [our_tricks, opponent_tricks]
                - trick_history: List of past tricks
                - my_partnership: 0 or 1
                
        Returns:
            Card to play (must be in legal_actions)
        """
        pass
    
    @abstractmethod
    def select_trump(self, hand: List[Card]) -> Suit:
        """
        Select trump suit given the first 5 cards.
        
        Args:
            hand: List of 5 Card objects
            
        Returns:
            Chosen trump Suit
        """
        pass
    
    def reset(self) -> None:
        """
        Reset agent state for a new game.
        
        Override this if your agent maintains state across turns.
        """
        pass
    
    def observe_action(self, player: int, card: Card) -> None:
        """
        Observe another player's action (for learning agents).
        
        Args:
            player: Player index (0-3) who played
            card: Card that was played
        """
        pass
    
    def game_over(self, won: bool, tricks_won: List[int]) -> None:
        """
        Called when game ends (for learning agents).
        
        Args:
            won: True if this agent's partnership won
            tricks_won: [partnership_0_tricks, partnership_1_tricks]
        """
        pass
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"

