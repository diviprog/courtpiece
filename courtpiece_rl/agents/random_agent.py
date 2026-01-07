"""
Random baseline agent for Court Piece.

Plays uniformly random legal moves. Used as a baseline to verify
that trained agents are learning meaningful strategies.
"""

import random
from typing import List, Dict, Any, Optional

from courtpiece_rl.agents.base_agent import BaseAgent
from courtpiece_rl.utils.cards import Card, Suit


class RandomAgent(BaseAgent):
    """
    Agent that plays random legal moves.
    
    This is the simplest possible baseline. Any trained agent
    should significantly outperform this.
    """
    
    def __init__(self, seed: Optional[int] = None, name: str = "RandomAgent"):
        """
        Initialize random agent.
        
        Args:
            seed: Random seed for reproducibility
            name: Agent name
        """
        super().__init__(name=name)
        self._rng = random.Random(seed)
    
    def select_action(self, observation: Dict[str, Any]) -> Card:
        """Select a random legal card."""
        legal_actions = observation["legal_actions"]
        if not legal_actions:
            raise ValueError("No legal actions available")
        return self._rng.choice(legal_actions)
    
    def select_trump(self, hand: List[Card]) -> Suit:
        """Select a random trump suit."""
        return self._rng.choice(list(Suit))
    
    def reset(self) -> None:
        """No state to reset."""
        pass

