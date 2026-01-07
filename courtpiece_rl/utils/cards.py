"""
Card representation utilities for Court Piece.

This module provides the fundamental card, suit, and deck abstractions
used throughout the game implementation.

Card Encoding:
- Each card has a unique index from 0-51
- Index = suit * 13 + rank
- Suit order: Spades (0), Hearts (1), Diamonds (2), Clubs (3)
- Rank order: 2 (0) ... A (12) - internal ordering for indexing
- Game ranking: A (high) > K > Q > J > 10 > 9 > 8 > 7 > 6 > 5 > 4 > 3 > 2 (low)
"""

from enum import IntEnum
from dataclasses import dataclass
from typing import List, Optional, Tuple
import random


class Suit(IntEnum):
    """Card suits with integer values for indexing."""
    SPADES = 0
    HEARTS = 1
    DIAMONDS = 2
    CLUBS = 3


class Rank(IntEnum):
    """
    Card ranks with integer values.
    
    Internal ordering is 2-A (0-12) for consistent indexing.
    Use rank_value() for game comparison (A=12 is highest).
    """
    TWO = 0
    THREE = 1
    FOUR = 2
    FIVE = 3
    SIX = 4
    SEVEN = 5
    EIGHT = 6
    NINE = 7
    TEN = 8
    JACK = 9
    QUEEN = 10
    KING = 11
    ACE = 12


# Display symbols
SUIT_SYMBOLS = {
    Suit.SPADES: "♠",
    Suit.HEARTS: "♥",
    Suit.DIAMONDS: "♦",
    Suit.CLUBS: "♣",
}

RANK_SYMBOLS = {
    Rank.TWO: "2",
    Rank.THREE: "3",
    Rank.FOUR: "4",
    Rank.FIVE: "5",
    Rank.SIX: "6",
    Rank.SEVEN: "7",
    Rank.EIGHT: "8",
    Rank.NINE: "9",
    Rank.TEN: "10",
    Rank.JACK: "J",
    Rank.QUEEN: "Q",
    Rank.KING: "K",
    Rank.ACE: "A",
}


@dataclass(frozen=True, order=True)
class Card:
    """
    Immutable card representation.
    
    Attributes:
        suit: The card's suit (Spades, Hearts, Diamonds, Clubs)
        rank: The card's rank (2-A)
    
    The card is hashable and can be used in sets/dicts.
    Ordering is by (suit, rank) for consistent sorting.
    """
    suit: Suit
    rank: Rank
    
    @property
    def index(self) -> int:
        """
        Unique index 0-51 for this card.
        
        Useful for one-hot encoding and neural network inputs.
        Formula: suit * 13 + rank
        """
        return self.suit * 13 + self.rank
    
    @classmethod
    def from_index(cls, index: int) -> "Card":
        """
        Create a card from its unique index (0-51).
        
        Args:
            index: Integer 0-51
            
        Returns:
            Card instance
            
        Raises:
            ValueError: If index is out of range
        """
        if not 0 <= index < 52:
            raise ValueError(f"Card index must be 0-51, got {index}")
        suit = Suit(index // 13)
        rank = Rank(index % 13)
        return cls(suit=suit, rank=rank)
    
    @classmethod
    def from_string(cls, s: str) -> "Card":
        """
        Parse a card from string representation.
        
        Accepts formats like "A♠", "10♥", "Ah", "10h", "AS", "10S"
        
        Args:
            s: String representation of card
            
        Returns:
            Card instance
            
        Raises:
            ValueError: If string cannot be parsed
        """
        s = s.strip().upper()
        if len(s) < 2:
            raise ValueError(f"Invalid card string: '{s}' (too short)")
        
        # Map suit characters
        suit_map = {
            "♠": Suit.SPADES, "S": Suit.SPADES,
            "♥": Suit.HEARTS, "H": Suit.HEARTS,
            "♦": Suit.DIAMONDS, "D": Suit.DIAMONDS,
            "♣": Suit.CLUBS, "C": Suit.CLUBS,
        }
        
        # Map rank characters
        rank_map = {
            "2": Rank.TWO, "3": Rank.THREE, "4": Rank.FOUR,
            "5": Rank.FIVE, "6": Rank.SIX, "7": Rank.SEVEN,
            "8": Rank.EIGHT, "9": Rank.NINE, "10": Rank.TEN,
            "J": Rank.JACK, "Q": Rank.QUEEN, "K": Rank.KING,
            "A": Rank.ACE,
        }
        
        # Handle 10 specially (2 chars for rank)
        if s.startswith("10"):
            rank_str = "10"
            suit_str = s[2:]
        else:
            rank_str = s[0]
            suit_str = s[1:]
        
        if rank_str not in rank_map:
            raise ValueError(f"Invalid rank: {rank_str}")
        if suit_str not in suit_map:
            raise ValueError(f"Invalid suit: {suit_str}")
            
        return cls(suit=suit_map[suit_str], rank=rank_map[rank_str])
    
    def beats(self, other: "Card", led_suit: Suit, trump_suit: Optional[Suit] = None) -> bool:
        """
        Determine if this card beats another card.
        
        Rules:
        1. Trump beats non-trump
        2. If both trump or both non-trump of led suit, higher rank wins
        3. Non-led, non-trump cards cannot win
        
        Args:
            other: The card to compare against
            led_suit: The suit that was led this trick
            trump_suit: The trump suit (None if no trump)
            
        Returns:
            True if this card beats the other card
        """
        self_is_trump = trump_suit is not None and self.suit == trump_suit
        other_is_trump = trump_suit is not None and other.suit == trump_suit
        
        # Trump beats non-trump
        if self_is_trump and not other_is_trump:
            return True
        if other_is_trump and not self_is_trump:
            return False
        
        # Both trump - higher rank wins
        if self_is_trump and other_is_trump:
            return self.rank > other.rank
        
        # Neither is trump
        self_follows = self.suit == led_suit
        other_follows = other.suit == led_suit
        
        # Card following suit beats card not following
        if self_follows and not other_follows:
            return True
        if other_follows and not self_follows:
            return False
        
        # Both follow suit (or neither follows) - higher rank wins
        if self_follows and other_follows:
            return self.rank > other.rank
        
        # Neither follows suit and no trump - first card played wins (return False)
        return False
    
    def __str__(self) -> str:
        """Human-readable string like 'A♠' or '10♥'."""
        return f"{RANK_SYMBOLS[self.rank]}{SUIT_SYMBOLS[self.suit]}"
    
    def __repr__(self) -> str:
        """Debug representation."""
        return f"Card({self.suit.name}, {self.rank.name})"


class Deck:
    """
    A standard 52-card deck with shuffling and dealing.
    
    The deck tracks which cards have been dealt and supports
    the 5-4-4 dealing pattern used in Court Piece.
    """
    
    def __init__(self, seed: Optional[int] = None):
        """
        Create a new shuffled deck.
        
        Args:
            seed: Random seed for reproducibility (None for random)
        """
        self._seed = seed
        self._rng = random.Random(seed)
        self.reset()
    
    def reset(self) -> None:
        """Reset and shuffle the deck (re-seeds RNG for reproducibility)."""
        self._rng = random.Random(self._seed)
        self._cards = [Card.from_index(i) for i in range(52)]
        self._rng.shuffle(self._cards)
        self._deal_index = 0
    
    def deal(self, n: int) -> List[Card]:
        """
        Deal n cards from the deck.
        
        Args:
            n: Number of cards to deal
            
        Returns:
            List of n cards
            
        Raises:
            ValueError: If not enough cards remain
        """
        if self._deal_index + n > 52:
            remaining = 52 - self._deal_index
            raise ValueError(f"Cannot deal {n} cards, only {remaining} remain")
        
        cards = self._cards[self._deal_index:self._deal_index + n]
        self._deal_index += n
        return cards
    
    def deal_court_piece(self) -> Tuple[List[List[Card]], List[List[Card]], List[List[Card]]]:
        """
        Deal cards in Court Piece pattern (5-4-4 to each player).
        
        Returns:
            Tuple of (first_five, second_four, third_four)
            Each element is a list of 4 hands (one per player)
            Player order: 0=dealer's left, 1, 2, 3 (clockwise)
        """
        # First round: 5 cards each
        first_five = [self.deal(5) for _ in range(4)]
        
        # Second round: 4 cards each
        second_four = [self.deal(4) for _ in range(4)]
        
        # Third round: 4 cards each
        third_four = [self.deal(4) for _ in range(4)]
        
        return first_five, second_four, third_four
    
    @property
    def remaining(self) -> int:
        """Number of cards remaining in deck."""
        return 52 - self._deal_index
    
    def __len__(self) -> int:
        """Total cards in a full deck (always 52)."""
        return 52


def cards_to_indices(cards: List[Card]) -> List[int]:
    """Convert a list of cards to their indices."""
    return [c.index for c in cards]


def indices_to_cards(indices: List[int]) -> List[Card]:
    """Convert a list of indices to cards."""
    return [Card.from_index(i) for i in indices]


def one_hot_encode_cards(cards: List[Card]) -> List[int]:
    """
    Create a 52-dimensional one-hot encoding of cards.
    
    Args:
        cards: List of cards to encode
        
    Returns:
        List of 52 integers (0 or 1)
    """
    encoding = [0] * 52
    for card in cards:
        encoding[card.index] = 1
    return encoding


def one_hot_encode_suit(suit: Optional[Suit]) -> List[int]:
    """
    Create a 4-dimensional one-hot encoding of a suit.
    
    Args:
        suit: Suit to encode (None for all zeros)
        
    Returns:
        List of 4 integers (0 or 1)
    """
    encoding = [0] * 4
    if suit is not None:
        encoding[suit] = 1
    return encoding

