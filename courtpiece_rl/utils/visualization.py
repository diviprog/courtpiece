"""
Visualization utilities for Court Piece games.

Provides text-based and graphical visualization of game states and replays.
"""

from typing import List, Optional, Dict, Any
import sys
from dataclasses import dataclass

from courtpiece_rl.environment.game_state import (
    GameState, GamePhase, Player, TrickState, get_partnership, get_partner
)
from courtpiece_rl.utils.cards import Card, Suit, SUIT_SYMBOLS, RANK_SYMBOLS


# ANSI color codes for terminal output
class Colors:
    """ANSI color codes for colored terminal output."""
    RESET = "\033[0m"
    BOLD = "\033[1m"
    RED = "\033[91m"      # Hearts, Diamonds
    BLACK = "\033[90m"    # Spades, Clubs
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"


SUIT_COLORS = {
    Suit.SPADES: Colors.BLACK,
    Suit.CLUBS: Colors.BLACK,
    Suit.HEARTS: Colors.RED,
    Suit.DIAMONDS: Colors.RED,
}


def colored_card(card: Card, use_color: bool = True) -> str:
    """Return colored string representation of a card."""
    card_str = str(card)
    if use_color and sys.stdout.isatty():
        color = SUIT_COLORS.get(card.suit, "")
        return f"{color}{card_str}{Colors.RESET}"
    return card_str


def format_hand(cards: List[Card], use_color: bool = True) -> str:
    """Format a hand of cards nicely grouped by suit."""
    if not cards:
        return "(empty)"
    
    by_suit = {s: [] for s in Suit}
    for card in sorted(cards):
        by_suit[card.suit].append(card)
    
    parts = []
    for suit in [Suit.SPADES, Suit.HEARTS, Suit.DIAMONDS, Suit.CLUBS]:
        suit_cards = by_suit[suit]
        if suit_cards:
            cards_str = "".join(RANK_SYMBOLS[c.rank] for c in sorted(suit_cards, reverse=True))
            if use_color and sys.stdout.isatty():
                color = SUIT_COLORS[suit]
                parts.append(f"{color}{SUIT_SYMBOLS[suit]}{cards_str}{Colors.RESET}")
            else:
                parts.append(f"{SUIT_SYMBOLS[suit]}{cards_str}")
    
    return " ".join(parts)


@dataclass
class GameReplay:
    """
    A recorded game for replay and analysis.
    
    Attributes:
        seed: Random seed used for the game
        dealer: Initial dealer
        trump_suit: Selected trump suit
        trump_selector: Player who selected trump
        tricks: List of completed tricks
        winner: Winning partnership (0 or 1)
        final_scores: Final trick counts [NS, EW]
    """
    seed: Optional[int]
    dealer: Player
    trump_suit: Suit
    trump_selector: Player
    tricks: List[Dict[str, Any]]
    winner: int
    final_scores: List[int]


class GameVisualizer:
    """
    Visualize Court Piece games in the terminal.
    
    Supports:
    - Live game visualization
    - Step-by-step replay
    - Hand comparison view
    """
    
    def __init__(self, use_color: bool = True, show_all_hands: bool = False):
        """
        Initialize visualizer.
        
        Args:
            use_color: Use ANSI colors in output
            show_all_hands: Show all players' hands (for debugging)
        """
        self.use_color = use_color and sys.stdout.isatty()
        self.show_all_hands = show_all_hands
    
    def _header(self, text: str) -> str:
        """Format a header line."""
        if self.use_color:
            return f"\n{Colors.BOLD}{Colors.CYAN}{'═' * 50}{Colors.RESET}\n{Colors.BOLD}{text}{Colors.RESET}\n{Colors.CYAN}{'═' * 50}{Colors.RESET}"
        return f"\n{'═' * 50}\n{text}\n{'═' * 50}"
    
    def print_game_state(self, game: GameState, perspective: Optional[Player] = None):
        """
        Print the current game state.
        
        Args:
            game: The game state to display
            perspective: Player's perspective to show (None for all hands)
        """
        # Header
        print(self._header("COURT PIECE"))
        
        # Game info
        trump_str = SUIT_SYMBOLS.get(game.trump_suit, "?") if game.trump_suit else "Not selected"
        if self.use_color and game.trump_suit:
            trump_color = SUIT_COLORS[game.trump_suit]
            trump_str = f"{trump_color}{trump_str}{Colors.RESET}"
        
        print(f"Trump: {trump_str}  |  Dealer: {game.dealer.name}  |  Phase: {game.phase.name}")
        print(f"Tricks - NS: {game.tricks_won[0]}, EW: {game.tricks_won[1]}")
        
        # Current trick
        if game.current_trick and game.current_trick.cards:
            print(f"\n{Colors.YELLOW}Current Trick:{Colors.RESET}" if self.use_color else "\nCurrent Trick:")
            leader = game.current_trick.leader
            for player, card in game.current_trick.cards:
                card_str = colored_card(card, self.use_color)
                marker = " ←" if player == leader else ""
                print(f"  {player.name}: {card_str}{marker}")
        
        # Current player
        if game.current_player:
            print(f"\nCurrent turn: {game.current_player.name}")
        
        # Hands
        print("\n" + "-" * 40)
        
        if self.show_all_hands or perspective is None:
            for player in Player:
                hand_str = format_hand(list(game.hands[player].cards), self.use_color)
                partnership = "NS" if get_partnership(player) == 0 else "EW"
                marker = " ← YOU" if player == perspective else ""
                print(f"{player.name} ({partnership}): {hand_str}{marker}")
        else:
            # Only show the perspective player's hand
            hand_str = format_hand(list(game.hands[perspective].cards), self.use_color)
            print(f"Your hand: {hand_str}")
            
            # Show legal actions
            if game.current_player == perspective and game.phase == GamePhase.TRICK_PLAY:
                legal = game.get_legal_actions()
                legal_str = format_hand(legal, self.use_color)
                print(f"Legal plays: {legal_str}")
        
        print()
    
    def print_trick_result(self, trick: TrickState, trump_suit: Optional[Suit], trick_num: int):
        """Print the result of a completed trick."""
        winner, winning_card = trick.get_winner(trump_suit)
        partnership = "NS" if get_partnership(winner) == 0 else "EW"
        
        print(f"\n--- Trick {trick_num} ---")
        for player, card in trick.cards:
            card_str = colored_card(card, self.use_color)
            marker = " ★" if player == winner else ""
            print(f"  {player.name}: {card_str}{marker}")
        print(f"  Winner: {winner.name} ({partnership})")
    
    def print_game_summary(self, game: GameState):
        """Print a summary of the completed game."""
        if not game.is_hand_complete:
            print("Game is not complete.")
            return
        
        print(self._header("GAME COMPLETE"))
        
        winner_partnership = game.winning_partnership
        winner_name = "North-South" if winner_partnership == 0 else "East-West"
        
        if self.use_color:
            print(f"{Colors.GREEN}Winner: {winner_name}{Colors.RESET}")
        else:
            print(f"Winner: {winner_name}")
        
        print(f"Final Score - NS: {game.tricks_won[0]}, EW: {game.tricks_won[1]}")
        print(f"Trump: {SUIT_SYMBOLS[game.trump_suit]} ({game.trump_selector.name}'s choice)")
        print(f"Total tricks played: {len(game.trick_history)}")


def play_visual_game(
    seed: Optional[int] = None,
    step_by_step: bool = True,
    show_all_hands: bool = True,
) -> GameState:
    """
    Play a complete game with random moves and visualize it.
    
    Args:
        seed: Random seed for reproducibility
        step_by_step: Pause after each trick
        show_all_hands: Show all players' hands
        
    Returns:
        The completed GameState
    """
    import random
    rng = random.Random(seed)
    
    viz = GameVisualizer(use_color=True, show_all_hands=show_all_hands)
    
    # Create game
    game = GameState(dealer=Player.NORTH, seed=seed)
    print(f"\n{'='*50}")
    print(f"Starting game with seed={seed}")
    print(f"Trump selector: {game.trump_selector.name}")
    
    # Show first 5 cards for trump selector
    first_five = list(game.hands[game.trump_selector].cards)
    print(f"Trump selector's first 5 cards: {format_hand(first_five)}")
    
    # Select trump randomly
    trump = rng.choice(list(Suit))
    game.select_trump(trump)
    print(f"Trump selected: {SUIT_SYMBOLS[trump]}")
    
    # Show initial state
    viz.print_game_state(game)
    
    if step_by_step:
        input("Press Enter to start...")
    
    trick_num = 0
    
    while not game.is_hand_complete:
        # Play a complete trick
        trick_start = len(game.trick_history)
        
        while not game.is_hand_complete and game.current_trick and len(game.current_trick.cards) < 4:
            player = game.current_player
            legal = game.get_legal_actions()
            card = rng.choice(legal)
            game.play_card(player, card)
        
        # Check if trick completed
        if len(game.trick_history) > trick_start:
            trick_num += 1
            completed_trick = game.trick_history[-1]
            viz.print_trick_result(completed_trick, game.trump_suit, trick_num)
            print(f"Score - NS: {game.tricks_won[0]}, EW: {game.tricks_won[1]}")
            
            if step_by_step and not game.is_hand_complete:
                input("Press Enter for next trick...")
    
    viz.print_game_summary(game)
    
    return game


if __name__ == "__main__":
    # Demo: play a visual game
    import sys
    
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    play_visual_game(seed=seed, step_by_step=False, show_all_hands=True)

