"""
Rule-based heuristic agent for Court Piece.

Implements simple but sensible heuristics for playing Court Piece.
Used as a stronger baseline than random play.
"""

from typing import List, Dict, Any, Optional, Set
from collections import defaultdict

from courtpiece_rl.agents.base_agent import BaseAgent
from courtpiece_rl.utils.cards import Card, Suit, Rank
from courtpiece_rl.environment.game_state import get_partnership, get_partner, Player


class RuleBasedAgent(BaseAgent):
    """
    Agent that uses simple heuristics to play Court Piece.
    
    Heuristics:
    1. Trump selection: Choose suit with most cards, prefer suits with aces
    2. Leading: Lead with high non-trump cards first, save trumps
    3. Following: 
       - If partner is winning, play low
       - If opponents are winning, try to win with minimum card
       - Trump only if necessary and worthwhile
    4. Trump management: Don't waste high trumps on low tricks
    """
    
    def __init__(self, name: str = "RuleBasedAgent"):
        super().__init__(name=name)
        self._cards_seen: Set[Card] = set()
    
    def reset(self) -> None:
        """Reset seen cards for new game."""
        self._cards_seen = set()
    
    def observe_action(self, player: int, card: Card) -> None:
        """Track cards that have been played."""
        self._cards_seen.add(card)
    
    def select_trump(self, hand: List[Card]) -> Suit:
        """
        Select trump based on hand strength.
        
        Strategy:
        - Count cards in each suit
        - Bonus for high cards (A, K, Q)
        - Choose suit with highest score
        """
        suit_scores = defaultdict(float)
        
        for card in hand:
            # Base point for having the card
            suit_scores[card.suit] += 1.0
            
            # Bonus for high cards
            if card.rank == Rank.ACE:
                suit_scores[card.suit] += 2.0
            elif card.rank == Rank.KING:
                suit_scores[card.suit] += 1.5
            elif card.rank == Rank.QUEEN:
                suit_scores[card.suit] += 1.0
            elif card.rank >= Rank.TEN:
                suit_scores[card.suit] += 0.5
        
        # Choose suit with highest score
        return max(suit_scores.keys(), key=lambda s: suit_scores[s])
    
    def select_action(self, observation: Dict[str, Any]) -> Card:
        """
        Select a card using heuristics.
        
        Decision tree:
        1. If leading: lead strategy
        2. If following: follow strategy
        """
        legal_actions = observation["legal_actions"]
        
        if not legal_actions:
            raise ValueError("No legal actions available")
        
        if len(legal_actions) == 1:
            return legal_actions[0]
        
        trump_suit = observation.get("trump_suit")
        current_trick = observation.get("current_trick")
        my_partnership = observation.get("my_partnership", 0)
        
        # Determine if we're leading
        if current_trick is None or len(current_trick.get("cards", [])) == 0:
            return self._lead_strategy(legal_actions, trump_suit, observation)
        else:
            return self._follow_strategy(legal_actions, trump_suit, current_trick, 
                                        my_partnership, observation)
    
    def _lead_strategy(self, legal_actions: List[Card], trump_suit: Optional[Suit],
                       observation: Dict[str, Any]) -> Card:
        """
        Strategy when leading a trick.
        
        - Lead with high non-trump cards to pull out opponent cards
        - Lead with low cards if we have trump control
        - Save high trumps for later
        """
        non_trump = [c for c in legal_actions if c.suit != trump_suit]
        trump = [c for c in legal_actions if c.suit == trump_suit]
        
        # Prefer leading non-trump
        if non_trump:
            # Lead with highest non-trump to potentially win or pull high cards
            # But prefer aces/kings of long suits
            suit_counts = defaultdict(list)
            for card in non_trump:
                suit_counts[card.suit].append(card)
            
            # Find best card to lead
            best_card = None
            best_score = -1
            
            for suit, cards in suit_counts.items():
                for card in cards:
                    score = 0
                    # High cards are good leads
                    score += card.rank
                    # Bonus for aces (likely to win)
                    if card.rank == Rank.ACE:
                        score += 5
                    # Bonus for kings in suits where we might have ace control
                    if card.rank == Rank.KING and any(c.rank == Rank.ACE for c in cards):
                        score += 3
                    
                    if score > best_score:
                        best_score = score
                        best_card = card
            
            return best_card if best_card else max(non_trump, key=lambda c: c.rank)
        
        # Must lead trump - lead lowest to preserve high trumps
        return min(trump, key=lambda c: c.rank)
    
    def _follow_strategy(self, legal_actions: List[Card], trump_suit: Optional[Suit],
                        current_trick: Dict[str, Any], my_partnership: int,
                        observation: Dict[str, Any]) -> Card:
        """
        Strategy when following in a trick.
        
        - Determine who's currently winning
        - If partner winning: play low
        - If opponent winning: try to win cheaply or duck
        """
        cards_played = current_trick.get("cards", [])
        led_suit = current_trick.get("led_suit")
        
        if not cards_played:
            # Shouldn't happen, but treat as lead
            return self._lead_strategy(legal_actions, trump_suit, observation)
        
        # Find current winner
        winning_player, winning_card = self._find_current_winner(
            cards_played, led_suit, trump_suit
        )
        
        # Determine if partner is winning
        partner_winning = self._is_partner(winning_player, my_partnership)
        
        # Separate legal actions by type
        following_suit = [c for c in legal_actions if c.suit == led_suit]
        trumps = [c for c in legal_actions if c.suit == trump_suit and c.suit != led_suit]
        other = [c for c in legal_actions if c not in following_suit and c not in trumps]
        
        if partner_winning:
            # Partner is winning - play low
            if following_suit:
                return min(following_suit, key=lambda c: c.rank)
            elif other:
                # Can't follow, play lowest non-trump
                return min(other, key=lambda c: c.rank)
            else:
                # Only have trumps - play lowest
                return min(trumps, key=lambda c: c.rank)
        else:
            # Opponent is winning - try to win
            return self._try_to_win(legal_actions, winning_card, led_suit, 
                                   trump_suit, following_suit, trumps, other)
    
    def _try_to_win(self, legal_actions: List[Card], winning_card: Card,
                    led_suit: Suit, trump_suit: Optional[Suit],
                    following_suit: List[Card], trumps: List[Card], 
                    other: List[Card]) -> Card:
        """Try to win the trick with minimum resources."""
        
        winning_is_trump = trump_suit is not None and winning_card.suit == trump_suit
        
        if following_suit:
            # Must follow suit
            if winning_is_trump:
                # Can't beat trump with non-trump, play lowest
                return min(following_suit, key=lambda c: c.rank)
            else:
                # Try to beat with minimum winning card
                winners = [c for c in following_suit if c.rank > winning_card.rank]
                if winners:
                    return min(winners, key=lambda c: c.rank)
                else:
                    # Can't win, play lowest
                    return min(following_suit, key=lambda c: c.rank)
        
        # Can't follow suit - can trump or discard
        if trumps and not winning_is_trump:
            # Can trump to win - use lowest trump
            return min(trumps, key=lambda c: c.rank)
        elif trumps and winning_is_trump:
            # Need to over-trump
            over_trumps = [c for c in trumps if c.rank > winning_card.rank]
            if over_trumps:
                return min(over_trumps, key=lambda c: c.rank)
            else:
                # Can't over-trump, discard
                if other:
                    return min(other, key=lambda c: c.rank)
                return min(trumps, key=lambda c: c.rank)
        else:
            # No trumps, just discard lowest
            return min(other, key=lambda c: c.rank) if other else legal_actions[0]
    
    def _find_current_winner(self, cards_played: List[tuple], led_suit: Suit,
                            trump_suit: Optional[Suit]) -> tuple:
        """Find the current winning player and card."""
        if not cards_played:
            return None, None
        
        winner_player = cards_played[0][0]  # Player enum or name
        winner_card = self._parse_card(cards_played[0][1])
        
        for player, card_data in cards_played[1:]:
            card = self._parse_card(card_data)
            if card.beats(winner_card, led_suit, trump_suit):
                winner_player = player
                winner_card = card
        
        return winner_player, winner_card
    
    def _parse_card(self, card_data) -> Card:
        """Parse card from various formats."""
        if isinstance(card_data, Card):
            return card_data
        elif isinstance(card_data, dict):
            # From observation format
            return Card.from_string(card_data.get("symbol", str(card_data)))
        else:
            return Card.from_string(str(card_data))
    
    def _is_partner(self, player, my_partnership: int) -> bool:
        """Check if a player is our partner."""
        if player is None:
            return False
        
        # Handle different player representations
        if isinstance(player, Player):
            return get_partnership(player) == my_partnership
        elif isinstance(player, str):
            player_map = {"NORTH": 0, "SOUTH": 0, "EAST": 1, "WEST": 1}
            return player_map.get(player.upper(), -1) == my_partnership
        elif isinstance(player, int):
            return (player % 2) == my_partnership
        
        return False

