"""
Performance metrics for Court Piece agents.

Provides detailed metrics beyond win rate:
- Trick efficiency
- Trump usage patterns
- Decision quality metrics
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from collections import defaultdict
import numpy as np

from courtpiece_rl.environment.game_state import GameState, Player, get_partnership
from courtpiece_rl.utils.cards import Card, Suit, Rank


@dataclass
class GameMetrics:
    """Metrics from a single game."""
    won: bool
    tricks_won: int
    tricks_lost: int
    trumps_played: int
    trumps_played_to_win: int
    aces_won_tricks: int
    low_cards_discarded: int  # Cards rank <= 5 played when not following suit
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "won": self.won,
            "tricks_won": self.tricks_won,
            "tricks_lost": self.tricks_lost,
            "trumps_played": self.trumps_played,
            "trumps_played_to_win": self.trumps_played_to_win,
            "aces_won_tricks": self.aces_won_tricks,
            "low_cards_discarded": self.low_cards_discarded,
        }


@dataclass  
class AggregateMetrics:
    """Aggregated metrics over multiple games."""
    games_played: int = 0
    wins: int = 0
    total_tricks_won: int = 0
    total_tricks_lost: int = 0
    total_trumps_played: int = 0
    total_trumps_won: int = 0
    total_aces_won: int = 0
    
    # Per-game metrics for statistical analysis
    games: List[GameMetrics] = field(default_factory=list)
    
    def add_game(self, metrics: GameMetrics) -> None:
        """Add a game's metrics."""
        self.games_played += 1
        self.wins += int(metrics.won)
        self.total_tricks_won += metrics.tricks_won
        self.total_tricks_lost += metrics.tricks_lost
        self.total_trumps_played += metrics.trumps_played
        self.total_trumps_won += metrics.trumps_played_to_win
        self.total_aces_won += metrics.aces_won_tricks
        self.games.append(metrics)
    
    @property
    def win_rate(self) -> float:
        return self.wins / self.games_played if self.games_played > 0 else 0.0
    
    @property
    def avg_tricks_won(self) -> float:
        return self.total_tricks_won / self.games_played if self.games_played > 0 else 0.0
    
    @property
    def trump_efficiency(self) -> float:
        """Ratio of trumps that won tricks."""
        return self.total_trumps_won / self.total_trumps_played if self.total_trumps_played > 0 else 0.0
    
    def summary(self) -> Dict[str, Any]:
        """Get summary statistics."""
        return {
            "games_played": self.games_played,
            "win_rate": f"{self.win_rate:.1%}",
            "avg_tricks_won": f"{self.avg_tricks_won:.2f}",
            "trump_efficiency": f"{self.trump_efficiency:.1%}",
            "total_aces_won": self.total_aces_won,
        }
    
    def __str__(self) -> str:
        s = self.summary()
        return (f"Games: {s['games_played']} | "
                f"Win Rate: {s['win_rate']} | "
                f"Avg Tricks: {s['avg_tricks_won']} | "
                f"Trump Eff: {s['trump_efficiency']}")


class MetricsCollector:
    """
    Collects detailed metrics during game play.
    
    Tracks:
    - Win/loss and trick statistics
    - Trump usage efficiency
    - High card effectiveness
    - Decision patterns
    """
    
    def __init__(self):
        self.current_game: Optional[Dict] = None
        self.aggregate = AggregateMetrics()
    
    def start_game(self, partnership: int, trump_suit: Suit) -> None:
        """Start collecting metrics for a new game."""
        self.current_game = {
            "partnership": partnership,
            "trump_suit": trump_suit,
            "tricks_won": 0,
            "tricks_lost": 0,
            "trumps_played": 0,
            "trumps_played_to_win": 0,
            "aces_won_tricks": 0,
            "low_cards_discarded": 0,
        }
    
    def record_trick(
        self,
        winner: Player,
        cards_played: List[tuple],
        led_suit: Suit,
    ) -> None:
        """Record metrics from a completed trick."""
        if self.current_game is None:
            return
        
        my_partnership = self.current_game["partnership"]
        trump_suit = self.current_game["trump_suit"]
        winner_partnership = get_partnership(winner)
        
        if winner_partnership == my_partnership:
            self.current_game["tricks_won"] += 1
        else:
            self.current_game["tricks_lost"] += 1
        
        # Analyze cards played
        for player, card in cards_played:
            if get_partnership(player) != my_partnership:
                continue
            
            # Track trump usage
            if card.suit == trump_suit:
                self.current_game["trumps_played"] += 1
                if player == winner:
                    self.current_game["trumps_played_to_win"] += 1
            
            # Track ace effectiveness
            if card.rank == Rank.ACE and player == winner:
                self.current_game["aces_won_tricks"] += 1
            
            # Track discards (playing off-suit non-trump)
            if card.suit != led_suit and card.suit != trump_suit:
                if card.rank <= Rank.FIVE:
                    self.current_game["low_cards_discarded"] += 1
    
    def end_game(self, won: bool) -> GameMetrics:
        """End game and return metrics."""
        if self.current_game is None:
            return None
        
        metrics = GameMetrics(
            won=won,
            tricks_won=self.current_game["tricks_won"],
            tricks_lost=self.current_game["tricks_lost"],
            trumps_played=self.current_game["trumps_played"],
            trumps_played_to_win=self.current_game["trumps_played_to_win"],
            aces_won_tricks=self.current_game["aces_won_tricks"],
            low_cards_discarded=self.current_game["low_cards_discarded"],
        )
        
        self.aggregate.add_game(metrics)
        self.current_game = None
        
        return metrics
    
    def get_aggregate(self) -> AggregateMetrics:
        """Get aggregate metrics."""
        return self.aggregate
    
    def reset(self) -> None:
        """Reset all metrics."""
        self.current_game = None
        self.aggregate = AggregateMetrics()

