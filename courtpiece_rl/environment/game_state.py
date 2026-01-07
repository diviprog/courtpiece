"""
Core game logic for Court Piece.

This module implements the complete game state management including:
- Player and partnership tracking
- Deal phases (5-4-4 distribution)
- Trump selection
- Trick play and winner determination
- Hand/game completion

The game state is designed to be fully observable by the GameState class,
while individual players receive masked observations through get_player_observation().
"""

from dataclasses import dataclass, field
from enum import IntEnum, auto
from typing import List, Optional, Tuple, Dict, Set
import copy

from courtpiece_rl.utils.cards import Card, Deck, Suit, Rank


class GamePhase(IntEnum):
    """Phases of a Court Piece hand."""
    DEALING_FIRST_FIVE = auto()  # Initial 5 cards dealt
    TRUMP_SELECTION = auto()      # Trump selector chooses trump
    DEALING_REMAINING = auto()    # Remaining 8 cards dealt (4+4)
    TRICK_PLAY = auto()           # Normal trick play
    HAND_COMPLETE = auto()        # Hand finished (one partnership won 7 tricks)


class Player(IntEnum):
    """
    Player positions at the table.
    
    Seating arrangement (clockwise):
        NORTH (0)
        EAST  (1)  
        SOUTH (2)
        WEST  (3)
    
    Partnerships:
        NORTH-SOUTH (players 0, 2)
        EAST-WEST (players 1, 3)
    """
    NORTH = 0
    EAST = 1
    SOUTH = 2
    WEST = 3


# Partnership mappings
PARTNERSHIPS = {
    Player.NORTH: 0,  # North-South is partnership 0
    Player.EAST: 1,   # East-West is partnership 1
    Player.SOUTH: 0,
    Player.WEST: 1,
}

PARTNERS = {
    Player.NORTH: Player.SOUTH,
    Player.SOUTH: Player.NORTH,
    Player.EAST: Player.WEST,
    Player.WEST: Player.EAST,
}


def next_player(player: Player) -> Player:
    """Get the next player clockwise."""
    return Player((player + 1) % 4)


def get_partnership(player: Player) -> int:
    """Get partnership index (0 or 1) for a player."""
    return PARTNERSHIPS[player]


def get_partner(player: Player) -> Player:
    """Get the partner of a player."""
    return PARTNERS[player]


@dataclass
@dataclass
class TrickState:
    """
    State of the current trick being played.
    
    Attributes:
        leader: Player who led this trick
        cards: List of (player, card) tuples in play order
        led_suit: Suit that was led (set after first card played)
    """
    leader: Player
    cards: List[Tuple[Player, Card]] = field(default_factory=list)
    led_suit: Optional[Suit] = None
    
    def add_card(self, player: Player, card: Card) -> None:
        """Add a card to the trick."""
        if len(self.cards) == 0:
            self.led_suit = card.suit
        self.cards.append((player, card))
    
    @property
    def current_player(self) -> Optional[Player]:
        """Get the player whose turn it is, or None if trick is complete."""
        if len(self.cards) >= 4:
            return None
        return Player((self.leader + len(self.cards)) % 4)
    
    @property
    def is_complete(self) -> bool:
        """Check if all 4 players have played."""
        return len(self.cards) == 4
    
    def get_winner(self, trump_suit: Optional[Suit]) -> Tuple[Player, Card]:
        """
        Determine the winner of a complete trick.
        
        Returns:
            Tuple of (winning_player, winning_card)
            
        Raises:
            ValueError: If trick is not complete
        """
        if not self.is_complete:
            raise ValueError("Cannot determine winner of incomplete trick")
        
        winner_player, winner_card = self.cards[0]
        
        for player, card in self.cards[1:]:
            if card.beats(winner_card, self.led_suit, trump_suit):
                winner_player, winner_card = player, card
        
        return winner_player, winner_card
    
    def get_cards_played(self) -> List[Card]:
        """Get list of cards played in this trick."""
        return [card for _, card in self.cards]
    
    def __len__(self) -> int:
        """Number of cards played in this trick."""
        return len(self.cards)


@dataclass
class PlayerHand:
    """
    A player's hand of cards.
    
    Tracks cards held and provides legal move generation.
    """
    cards: Set[Card] = field(default_factory=set)
    
    def add_cards(self, cards: List[Card]) -> None:
        """Add cards to hand."""
        self.cards.update(cards)
    
    def remove_card(self, card: Card) -> None:
        """Remove a card from hand."""
        if card not in self.cards:
            raise ValueError(f"Card {card} not in hand")
        self.cards.remove(card)
    
    def has_suit(self, suit: Suit) -> bool:
        """Check if hand contains any cards of a suit."""
        return any(c.suit == suit for c in self.cards)
    
    def get_cards_of_suit(self, suit: Suit) -> List[Card]:
        """Get all cards of a specific suit."""
        return [c for c in self.cards if c.suit == suit]
    
    def get_legal_plays(self, led_suit: Optional[Suit]) -> List[Card]:
        """
        Get legal cards to play.
        
        Rules:
        - If leading (led_suit is None), any card is legal
        - Must follow suit if possible
        - If void in led suit, any card is legal
        
        Returns:
            List of legal cards (sorted by suit then rank for consistency)
        """
        if led_suit is None or not self.has_suit(led_suit):
            # Can play anything
            return sorted(self.cards)
        else:
            # Must follow suit
            return sorted(self.get_cards_of_suit(led_suit))
    
    def __len__(self) -> int:
        """Number of cards in hand."""
        return len(self.cards)
    
    def __contains__(self, card: Card) -> bool:
        """Check if card is in hand."""
        return card in self.cards
    
    def __iter__(self):
        """Iterate over cards in hand."""
        return iter(sorted(self.cards))


class GameState:
    """
    Complete game state for Court Piece.
    
    This class manages the full game state and enforces all rules.
    It provides methods for:
    - Dealing cards
    - Selecting trump
    - Playing tricks
    - Querying legal actions
    - Getting player-specific observations
    
    Attributes:
        phase: Current game phase
        dealer: Player who dealt
        trump_selector: Player who selects trump (dealer's left)
        trump_suit: Selected trump suit (None until selected)
        hands: Dict mapping Player to their hand
        tricks_won: List of [partnership_0_tricks, partnership_1_tricks]
        trick_history: List of completed TrickState objects
        current_trick: Current trick being played (None between tricks)
    """
    
    TRICKS_TO_WIN = 7
    TOTAL_TRICKS = 13
    
    def __init__(self, dealer: Player = Player.NORTH, seed: Optional[int] = None):
        """
        Initialize a new game.
        
        Args:
            dealer: Player who is dealing this hand
            seed: Random seed for deck shuffling
        """
        self.dealer = dealer
        self.trump_selector = next_player(dealer)  # Left of dealer
        self.trump_suit: Optional[Suit] = None
        
        self.hands: Dict[Player, PlayerHand] = {p: PlayerHand() for p in Player}
        self.tricks_won = [0, 0]  # [NS tricks, EW tricks]
        self.trick_history: List[TrickState] = []
        self.current_trick: Optional[TrickState] = None
        
        self._deck = Deck(seed=seed)
        self.phase = GamePhase.DEALING_FIRST_FIVE
        
        # Deal first 5 cards
        self._deal_first_five()
    
    def _deal_first_five(self) -> None:
        """Deal first 5 cards to each player."""
        # Player order: trump_selector is first (dealer's left)
        player_order = [Player((self.trump_selector + i) % 4) for i in range(4)]
        
        # Deal 5 cards to each player in order
        for player in player_order:
            cards = self._deck.deal(5)
            self.hands[player].add_cards(cards)
        
        self.phase = GamePhase.TRUMP_SELECTION
    
    def get_trump_selector_hand(self) -> List[Card]:
        """Get the trump selector's first 5 cards (for trump selection UI)."""
        return sorted(self.hands[self.trump_selector].cards)
    
    def select_trump(self, suit: Suit) -> None:
        """
        Select the trump suit.
        
        Args:
            suit: The chosen trump suit
            
        Raises:
            ValueError: If not in trump selection phase
        """
        if self.phase != GamePhase.TRUMP_SELECTION:
            raise ValueError(f"Cannot select trump in phase {self.phase}")
        
        self.trump_suit = suit
        self.phase = GamePhase.DEALING_REMAINING
        self._deal_remaining()
    
    def _deal_remaining(self) -> None:
        """Deal remaining 8 cards (4+4) to each player."""
        # The deck already dealt first 5, now deal remaining
        # We need to deal 4+4 more to each player
        # Player order same as initial deal
        player_order = [Player((self.trump_selector + i) % 4) for i in range(4)]
        
        # Deal 4 cards each
        for player in player_order:
            cards = self._deck.deal(4)
            self.hands[player].add_cards(cards)
        
        # Deal another 4 cards each
        for player in player_order:
            cards = self._deck.deal(4)
            self.hands[player].add_cards(cards)
        
        self.phase = GamePhase.TRICK_PLAY
        # Start first trick - trump selector leads
        self.current_trick = TrickState(leader=self.trump_selector)
    
    @property
    def current_player(self) -> Optional[Player]:
        """Get the player whose turn it is."""
        if self.phase == GamePhase.TRUMP_SELECTION:
            return self.trump_selector
        elif self.phase == GamePhase.TRICK_PLAY and self.current_trick is not None:
            return self.current_trick.current_player
        return None
    
    def get_legal_actions(self, player: Optional[Player] = None) -> List[Card]:
        """
        Get legal actions for a player.
        
        Args:
            player: Player to get actions for (default: current player)
            
        Returns:
            List of legal cards to play
            
        Raises:
            ValueError: If player cannot act
        """
        if player is None:
            player = self.current_player
        
        if player is None:
            raise ValueError("No current player")
        
        if self.phase == GamePhase.TRUMP_SELECTION:
            if player != self.trump_selector:
                raise ValueError(f"Only {self.trump_selector} can select trump")
            # Return suits as "actions" - caller should use select_trump()
            return []  # Use get_legal_trump_selections() instead
        
        if self.phase != GamePhase.TRICK_PLAY:
            raise ValueError(f"Cannot get actions in phase {self.phase}")
        
        if player != self.current_player:
            raise ValueError(f"Not {player}'s turn")
        
        led_suit = self.current_trick.led_suit if self.current_trick else None
        return self.hands[player].get_legal_plays(led_suit)
    
    def get_legal_trump_selections(self) -> List[Suit]:
        """Get legal trump suit selections."""
        if self.phase != GamePhase.TRUMP_SELECTION:
            return []
        return list(Suit)
    
    def play_card(self, player: Player, card: Card) -> Tuple[bool, Optional[Player]]:
        """
        Play a card.
        
        Args:
            player: Player playing the card
            card: Card to play
            
        Returns:
            Tuple of (trick_complete, trick_winner or None)
            
        Raises:
            ValueError: If move is illegal
        """
        if self.phase != GamePhase.TRICK_PLAY:
            raise ValueError(f"Cannot play cards in phase {self.phase}")
        
        if player != self.current_player:
            raise ValueError(f"Not {player}'s turn, current player is {self.current_player}")
        
        legal_cards = self.get_legal_actions(player)
        if card not in legal_cards:
            raise ValueError(f"Card {card} is not legal. Legal cards: {legal_cards}")
        
        # Remove card from hand and add to trick
        self.hands[player].remove_card(card)
        self.current_trick.add_card(player, card)
        
        # Check if trick is complete
        if self.current_trick.is_complete:
            winner, _ = self.current_trick.get_winner(self.trump_suit)
            partnership = get_partnership(winner)
            self.tricks_won[partnership] += 1
            
            # Save trick to history
            self.trick_history.append(self.current_trick)
            
            # Check for hand completion
            if self.tricks_won[partnership] >= self.TRICKS_TO_WIN:
                self.phase = GamePhase.HAND_COMPLETE
                self.current_trick = None
                return True, winner
            
            # Start new trick
            self.current_trick = TrickState(leader=winner)
            return True, winner
        
        return False, None
    
    @property
    def is_hand_complete(self) -> bool:
        """Check if the hand is complete."""
        return self.phase == GamePhase.HAND_COMPLETE
    
    @property
    def winning_partnership(self) -> Optional[int]:
        """Get the winning partnership (0 or 1), or None if hand not complete."""
        if not self.is_hand_complete:
            return None
        return 0 if self.tricks_won[0] >= self.TRICKS_TO_WIN else 1
    
    def get_player_observation(self, player: Player) -> Dict:
        """
        Get the observation for a specific player.
        
        This provides ONLY the information that player should know:
        - Their own hand
        - Trump suit (after selection)
        - Cards played in current and previous tricks
        - Trick counts
        - Current trick leader
        - Their position relative to dealer
        
        CRITICAL: This must NOT leak other players' hands.
        
        Returns:
            Dict containing observation data
        """
        obs = {
            "player": player,
            "phase": self.phase,
            "dealer": self.dealer,
            "trump_selector": self.trump_selector,
            "trump_suit": self.trump_suit,
            "hand": sorted(self.hands[player].cards),
            "hand_size": len(self.hands[player]),
            "tricks_won": list(self.tricks_won),
            "my_partnership": get_partnership(player),
            "partner": get_partner(player),
            "trick_history": [
                {
                    "leader": trick.leader,
                    "cards": trick.cards.copy(),
                    "winner": trick.get_winner(self.trump_suit)[0]
                }
                for trick in self.trick_history
            ],
        }
        
        # Current trick info (if in trick play)
        if self.current_trick:
            obs["current_trick"] = {
                "leader": self.current_trick.leader,
                "cards": self.current_trick.cards.copy(),
                "led_suit": self.current_trick.led_suit,
            }
            obs["current_player"] = self.current_trick.current_player
        else:
            obs["current_trick"] = None
            obs["current_player"] = None
        
        # Legal actions
        if player == self.current_player:
            if self.phase == GamePhase.TRUMP_SELECTION:
                obs["legal_actions"] = list(Suit)
                obs["action_type"] = "trump_selection"
            elif self.phase == GamePhase.TRICK_PLAY:
                obs["legal_actions"] = self.get_legal_actions(player)
                obs["action_type"] = "play_card"
            else:
                obs["legal_actions"] = []
                obs["action_type"] = None
        else:
            obs["legal_actions"] = []
            obs["action_type"] = None
        
        # Other players' hand sizes (public info in real game)
        obs["other_hand_sizes"] = {
            p: len(self.hands[p]) for p in Player if p != player
        }
        
        return obs
    
    def get_cards_played(self) -> Set[Card]:
        """Get all cards that have been played."""
        played = set()
        for trick in self.trick_history:
            for _, card in trick.cards:
                played.add(card)
        if self.current_trick:
            for _, card in self.current_trick.cards:
                played.add(card)
        return played
    
    def get_cards_remaining(self) -> Set[Card]:
        """Get all cards not yet played (in hands)."""
        all_cards = set(Card.from_index(i) for i in range(52))
        return all_cards - self.get_cards_played()
    
    def copy(self) -> "GameState":
        """Create a deep copy of the game state."""
        return copy.deepcopy(self)
    
    def __str__(self) -> str:
        """Human-readable state summary."""
        lines = [
            f"=== Court Piece Game State ===",
            f"Phase: {self.phase.name}",
            f"Dealer: {self.dealer.name}, Trump Selector: {self.trump_selector.name}",
            f"Trump: {SUIT_SYMBOLS.get(self.trump_suit, 'Not selected') if self.trump_suit else 'Not selected'}",
            f"Tricks: NS={self.tricks_won[0]}, EW={self.tricks_won[1]}",
        ]
        
        if self.current_player:
            lines.append(f"Current Player: {self.current_player.name}")
        
        if self.current_trick and self.current_trick.cards:
            trick_str = ", ".join(f"{p.name}:{c}" for p, c in self.current_trick.cards)
            lines.append(f"Current Trick: {trick_str}")
        
        for player in Player:
            hand_str = " ".join(str(c) for c in sorted(self.hands[player].cards))
            lines.append(f"{player.name}: {hand_str}")
        
        return "\n".join(lines)


# Import for __str__ method
from courtpiece_rl.utils.cards import SUIT_SYMBOLS

