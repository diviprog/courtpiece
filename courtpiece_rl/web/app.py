"""
Simple Flask web app to visualize Court Piece games.

Run with: python -m courtpiece_rl.web.app
Then open: http://localhost:5000

For human vs bot mode: http://localhost:5000/play
"""

from flask import Flask, render_template, jsonify, request
import random
from typing import Dict, Any, List, Optional
from pathlib import Path
import os

from courtpiece_rl.environment.game_state import (
    GameState, GamePhase, Player, get_partnership, get_partner
)
from courtpiece_rl.utils.cards import Card, Suit, SUIT_SYMBOLS

app = Flask(__name__)

# Store active games
games: Dict[str, Dict[str, Any]] = {}

# Global bot agent (loaded lazily)
_bot_agent = None
_bot_type = None  # 'dqn' or 'rule_based'


def get_bot_agent():
    """Get or create bot agent, trying DQN first, falling back to rule-based."""
    global _bot_agent, _bot_type
    
    if _bot_agent is not None:
        return _bot_agent, _bot_type
    
    # Try to load trained DQN model
    model_paths = [
        Path("checkpoints/final_model.pt"),
        Path("checkpoints/checkpoint_5000.pt"),
        Path("checkpoints/checkpoint_4000.pt"),
        Path("checkpoints/checkpoint_3000.pt"),
    ]
    
    for model_path in model_paths:
        if model_path.exists():
            try:
                from courtpiece_rl.agents.dqn_agent import DQNAgent
                agent = DQNAgent(name="DQNBot", device="cpu")
                agent.load(str(model_path))
                agent.set_training(False)
                agent.epsilon = 0.0  # No exploration
                _bot_agent = agent
                _bot_type = "dqn"
                print(f"Loaded DQN model from {model_path}")
                return _bot_agent, _bot_type
            except Exception as e:
                print(f"Failed to load DQN from {model_path}: {e}")
                continue
    
    # Fall back to rule-based agent
    from courtpiece_rl.agents.rule_based_agent import RuleBasedAgent
    _bot_agent = RuleBasedAgent(name="RuleBot")
    _bot_type = "rule_based"
    print("Using rule-based agent (no trained model found)")
    return _bot_agent, _bot_type


def game_to_dict(game: GameState, game_id: str) -> Dict[str, Any]:
    """Convert game state to JSON-serializable dict."""
    
    # Format hands
    hands = {}
    for player in Player:
        cards = sorted(game.hands[player].cards)
        hands[player.name] = [
            {"suit": c.suit.name, "rank": c.rank.name, "symbol": str(c), "index": c.index}
            for c in cards
        ]
    
    # Current trick
    current_trick = None
    if game.current_trick and game.current_trick.cards:
        current_trick = {
            "leader": game.current_trick.leader.name,
            "cards": [
                {"player": p.name, "card": str(c), "suit": c.suit.name, "rank": c.rank.name}
                for p, c in game.current_trick.cards
            ]
        }
    
    # Trick history
    trick_history = []
    for i, trick in enumerate(game.trick_history):
        winner, winning_card = trick.get_winner(game.trump_suit)
        trick_history.append({
            "number": i + 1,
            "leader": trick.leader.name,
            "cards": [
                {"player": p.name, "card": str(c)}
                for p, c in trick.cards
            ],
            "winner": winner.name
        })
    
    # Legal actions for current player
    legal_actions = []
    if game.current_player and game.phase == GamePhase.TRICK_PLAY:
        legal_actions = [
            {"index": c.index, "symbol": str(c)}
            for c in game.get_legal_actions()
        ]
    
    return {
        "game_id": game_id,
        "phase": game.phase.name,
        "dealer": game.dealer.name,
        "trump_selector": game.trump_selector.name,
        "trump_suit": game.trump_suit.name if game.trump_suit else None,
        "trump_symbol": SUIT_SYMBOLS.get(game.trump_suit) if game.trump_suit else None,
        "current_player": game.current_player.name if game.current_player else None,
        "tricks_won": {"NS": game.tricks_won[0], "EW": game.tricks_won[1]},
        "hands": hands,
        "current_trick": current_trick,
        "trick_history": trick_history,
        "is_complete": game.is_hand_complete,
        "winner": ("North-South" if game.winning_partnership == 0 else "East-West") if game.is_hand_complete else None,
        "legal_actions": legal_actions
    }


def get_observation_for_player(game: GameState, player: Player) -> Dict[str, Any]:
    """Create observation dict for a specific player (for bot)."""
    hand_cards = list(game.hands[player].cards)
    
    # Cards played in current trick
    played_cards = []
    if game.current_trick:
        played_cards = [c for _, c in game.current_trick.cards]
    
    # All played cards from history
    all_played = []
    for trick in game.trick_history:
        all_played.extend([c for _, c in trick.cards])
    all_played.extend(played_cards)
    
    # Legal actions
    legal_actions = game.get_legal_actions() if game.current_player == player else []
    
    return {
        "hand": hand_cards,
        "trump_suit": game.trump_suit,
        "current_trick": game.current_trick,
        "trick_history": game.trick_history,
        "tricks_won": game.tricks_won,
        "player_position": player,
        "legal_actions": legal_actions,
        "played_cards": all_played,
    }


# ==================== Original Routes (Rule Verification Mode) ====================

@app.route("/")
def index():
    """Serve the main page."""
    return render_template("index.html")


@app.route("/api/new_game", methods=["POST"])
def new_game():
    """Start a new game."""
    data = request.json or {}
    seed = data.get("seed", random.randint(0, 999999))
    
    game_id = f"game_{seed}"
    game = GameState(dealer=Player.NORTH, seed=seed)
    
    # Auto-select trump based on best suit
    hand = list(game.hands[game.trump_selector].cards)
    suit_counts = {s: sum(1 for c in hand if c.suit == s) for s in Suit}
    best_suit = max(suit_counts, key=suit_counts.get)
    game.select_trump(best_suit)
    
    games[game_id] = {"game": game, "seed": seed}
    
    return jsonify(game_to_dict(game, game_id))


@app.route("/api/play_card", methods=["POST"])
def play_card():
    """Play a specific card."""
    data = request.json
    game_id = data.get("game_id")
    card_index = data.get("card_index")
    
    if game_id not in games:
        return jsonify({"error": "Game not found"}), 404
    
    game = games[game_id]["game"]
    
    if game.is_hand_complete:
        return jsonify({"error": "Game is complete"}), 400
    
    try:
        card = Card.from_index(card_index)
        player = game.current_player
        game.play_card(player, card)
        return jsonify(game_to_dict(game, game_id))
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/play_random", methods=["POST"])
def play_random():
    """Play a random legal card for the current player."""
    data = request.json
    game_id = data.get("game_id")
    
    if game_id not in games:
        return jsonify({"error": "Game not found"}), 404
    
    game = games[game_id]["game"]
    
    if game.is_hand_complete:
        return jsonify({"error": "Game is complete"}), 400
    
    legal = game.get_legal_actions()
    card = random.choice(legal)
    player = game.current_player
    game.play_card(player, card)
    
    return jsonify(game_to_dict(game, game_id))


@app.route("/api/play_trick", methods=["POST"])
def play_trick():
    """Play a complete trick with random moves."""
    data = request.json
    game_id = data.get("game_id")
    
    if game_id not in games:
        return jsonify({"error": "Game not found"}), 404
    
    game = games[game_id]["game"]
    
    if game.is_hand_complete:
        return jsonify({"error": "Game is complete"}), 400
    
    # Play until trick is complete or game ends
    initial_tricks = len(game.trick_history)
    while not game.is_hand_complete and len(game.trick_history) == initial_tricks:
        legal = game.get_legal_actions()
        card = random.choice(legal)
        player = game.current_player
        game.play_card(player, card)
    
    return jsonify(game_to_dict(game, game_id))


@app.route("/api/play_full_game", methods=["POST"])
def play_full_game():
    """Play the entire game with random moves."""
    data = request.json
    game_id = data.get("game_id")
    
    if game_id not in games:
        return jsonify({"error": "Game not found"}), 404
    
    game = games[game_id]["game"]
    
    while not game.is_hand_complete:
        legal = game.get_legal_actions()
        card = random.choice(legal)
        player = game.current_player
        game.play_card(player, card)
    
    return jsonify(game_to_dict(game, game_id))


@app.route("/api/game_state/<game_id>")
def get_game_state(game_id: str):
    """Get current game state."""
    if game_id not in games:
        return jsonify({"error": "Game not found"}), 404
    
    game = games[game_id]["game"]
    return jsonify(game_to_dict(game, game_id))


# ==================== Human vs Bot Mode ====================

@app.route("/play")
def play_page():
    """Serve the human vs bot play page."""
    return render_template("play.html")


@app.route("/api/play/new_game", methods=["POST"])
def play_new_game():
    """Start a new human vs bot game. Human is always South."""
    seed = random.randint(0, 999999)
    game_id = f"play_{seed}"
    
    # Human is South, dealer rotates
    game = GameState(dealer=Player.NORTH, seed=seed)
    
    games[game_id] = {
        "game": game,
        "seed": seed,
        "human_player": Player.SOUTH,
        "mode": "human_vs_bot"
    }
    
    # Check if human needs to select trump
    needs_trump = game.trump_selector == Player.SOUTH
    
    if not needs_trump:
        # Bot selects trump
        bot_agent, _ = get_bot_agent()
        trump_hand = list(game.hands[game.trump_selector].cards)
        trump_suit = bot_agent.select_trump(trump_hand)
        game.select_trump(trump_suit)
    
    return jsonify({
        "state": game_to_dict(game, game_id),
        "needs_trump_selection": needs_trump
    })


@app.route("/api/play/select_trump", methods=["POST"])
def play_select_trump():
    """Human selects trump suit."""
    data = request.json
    game_id = data.get("game_id")
    suit_name = data.get("suit")
    
    if game_id not in games:
        return jsonify({"error": "Game not found"}), 404
    
    game = games[game_id]["game"]
    
    try:
        suit = Suit[suit_name]
        game.select_trump(suit)
        return jsonify(game_to_dict(game, game_id))
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/play/play_card", methods=["POST"])
def play_human_card():
    """Human plays a card."""
    data = request.json
    game_id = data.get("game_id")
    card_index = data.get("card_index")
    
    if game_id not in games:
        return jsonify({"error": "Game not found"}), 404
    
    game = games[game_id]["game"]
    
    if game.is_hand_complete:
        return jsonify({"error": "Game is complete"}), 400
    
    if game.current_player != Player.SOUTH:
        return jsonify({"error": "Not your turn"}), 400
    
    try:
        card = Card.from_index(card_index)
        game.play_card(Player.SOUTH, card)
        return jsonify(game_to_dict(game, game_id))
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/play/bot_move", methods=["POST"])
def play_bot_move():
    """Bot makes a move."""
    data = request.json
    game_id = data.get("game_id")
    
    if game_id not in games:
        return jsonify({"error": "Game not found"}), 404
    
    game = games[game_id]["game"]
    
    if game.is_hand_complete:
        return jsonify({"error": "Game is complete", "state": game_to_dict(game, game_id)}), 200
    
    if game.current_player == Player.SOUTH:
        return jsonify({"error": "It's the human's turn", "state": game_to_dict(game, game_id)}), 200
    
    bot_agent, bot_type = get_bot_agent()
    current_player = game.current_player
    
    # Get observation for bot
    obs = get_observation_for_player(game, current_player)
    
    # Bot selects action
    try:
        if bot_type == "dqn":
            card = bot_agent.select_action(obs)
            # Make sure it's a legal action
            legal = game.get_legal_actions()
            if card not in legal:
                # Fallback to random legal action
                card = random.choice(legal)
        else:
            # Rule-based agent
            card = bot_agent.select_action(obs)
        
        game.play_card(current_player, card)
        
        return jsonify({
            "state": game_to_dict(game, game_id),
            "card_played": str(card),
            "player": current_player.name,
            "bot_type": bot_type
        })
    except Exception as e:
        # Fallback to random
        legal = game.get_legal_actions()
        card = random.choice(legal)
        game.play_card(current_player, card)
        return jsonify({
            "state": game_to_dict(game, game_id),
            "card_played": str(card),
            "player": current_player.name,
            "bot_type": "random_fallback",
            "error": str(e)
        })


@app.route("/api/play/bot_type")
def get_bot_type():
    """Get info about the current bot."""
    _, bot_type = get_bot_agent()
    return jsonify({
        "bot_type": bot_type,
        "description": "DQN Neural Network" if bot_type == "dqn" else "Rule-Based Heuristic"
    })


if __name__ == "__main__":
    print("\n" + "="*60)
    print("Court Piece Web Interface")
    print("="*60)
    print("Rule Verification Mode: http://localhost:5000")
    print("Human vs Bot Mode:      http://localhost:5000/play")
    print("="*60 + "\n")
    
    # Pre-load bot agent
    get_bot_agent()
    
    app.run(debug=True, port=5000)
