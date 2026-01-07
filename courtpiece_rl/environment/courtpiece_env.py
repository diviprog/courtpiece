"""
Gymnasium environment wrapper for Court Piece.

This provides a standard Gymnasium interface for single-agent RL,
where one agent plays against 3 other agents (which can be any policy).

For multi-agent training, use multiagent_env.py instead.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Optional, Tuple, Dict, Any, List, Callable

from courtpiece_rl.environment.game_state import (
    GameState, GamePhase, Player, get_partnership, get_partner
)
from courtpiece_rl.utils.cards import Card, Suit, one_hot_encode_cards, one_hot_encode_suit


class CourtPieceEnv(gym.Env):
    """
    Gymnasium environment for Court Piece card game.
    
    This environment represents a single player's perspective in Court Piece.
    The agent controls one player, while opponents use provided policies.
    
    Observation Space:
        A dict containing:
        - hand: One-hot encoding of cards in hand (52,)
        - trump_suit: One-hot encoding of trump suit (4,)
        - cards_played: One-hot encoding of all cards played (52,)
        - current_trick: Cards in current trick (4, 52) one-hot
        - tricks_won: Normalized trick counts [our_tricks, their_tricks] (2,)
        - is_leader: Whether we lead this trick (1,)
        - legal_action_mask: Which actions are legal (52,)
    
    Action Space:
        Discrete(52) - index of card to play
        Illegal actions are masked in the observation
    
    Rewards:
        - +1 for winning a trick
        - -1 for losing a trick
        - +10 for winning the hand (reaching 7 tricks)
        - -10 for losing the hand
    """
    
    metadata = {"render_modes": ["human", "ansi"], "render_fps": 1}
    
    def __init__(
        self,
        agent_player: Player = Player.SOUTH,
        opponent_policy: Optional[Callable] = None,
        render_mode: Optional[str] = None,
        seed: Optional[int] = None,
    ):
        """
        Initialize the Court Piece environment.
        
        Args:
            agent_player: Which player position the agent controls
            opponent_policy: Function(observation, legal_actions) -> action for opponents
                            If None, opponents play randomly
            render_mode: "human" for visual output, "ansi" for text
            seed: Random seed for reproducibility
        """
        super().__init__()
        
        self.agent_player = agent_player
        self.opponent_policy = opponent_policy or self._random_policy
        self.render_mode = render_mode
        self._seed = seed
        
        # Define observation space
        self.observation_space = spaces.Dict({
            "hand": spaces.MultiBinary(52),
            "trump_suit": spaces.MultiBinary(4),
            "cards_played": spaces.MultiBinary(52),
            "current_trick": spaces.MultiBinary(4 * 52),  # Flattened
            "tricks_won": spaces.Box(low=0, high=1, shape=(2,), dtype=np.float32),
            "is_leader": spaces.MultiBinary(1),
            "legal_action_mask": spaces.MultiBinary(52),
        })
        
        # Action space: play one of 52 possible cards
        self.action_space = spaces.Discrete(52)
        
        self.game: Optional[GameState] = None
        self._np_random: Optional[np.random.Generator] = None
    
    def _random_policy(self, observation: Dict, legal_actions: List[Card]) -> Card:
        """Default random opponent policy."""
        return self._np_random.choice(legal_actions)
    
    def _get_observation(self) -> Dict[str, np.ndarray]:
        """Build observation dict from current game state."""
        obs = self.game.get_player_observation(self.agent_player)
        
        # Hand encoding
        hand = np.array(one_hot_encode_cards(obs["hand"]), dtype=np.int8)
        
        # Trump suit encoding
        trump = np.array(one_hot_encode_suit(obs["trump_suit"]), dtype=np.int8)
        
        # Cards played encoding
        played_cards = self.game.get_cards_played()
        cards_played = np.array(one_hot_encode_cards(list(played_cards)), dtype=np.int8)
        
        # Current trick encoding (4 positions, each 52-dim one-hot)
        current_trick = np.zeros(4 * 52, dtype=np.int8)
        if obs["current_trick"]:
            for i, (player, card) in enumerate(obs["current_trick"]["cards"]):
                # Position relative to leader
                pos = (player - obs["current_trick"]["leader"]) % 4
                current_trick[pos * 52 + card.index] = 1
        
        # Tricks won (normalized to [0, 1])
        my_partnership = obs["my_partnership"]
        our_tricks = obs["tricks_won"][my_partnership]
        their_tricks = obs["tricks_won"][1 - my_partnership]
        tricks_won = np.array([our_tricks / 13.0, their_tricks / 13.0], dtype=np.float32)
        
        # Is leader flag
        is_leader = np.array([1 if obs["current_trick"] and 
                             obs["current_trick"]["leader"] == self.agent_player else 0], 
                            dtype=np.int8)
        
        # Legal action mask
        legal_mask = np.zeros(52, dtype=np.int8)
        if obs["action_type"] == "play_card":
            for card in obs["legal_actions"]:
                legal_mask[card.index] = 1
        
        return {
            "hand": hand,
            "trump_suit": trump,
            "cards_played": cards_played,
            "current_trick": current_trick,
            "tricks_won": tricks_won,
            "is_leader": is_leader,
            "legal_action_mask": legal_mask,
        }
    
    def _get_info(self) -> Dict[str, Any]:
        """Get additional info about the game state."""
        return {
            "phase": self.game.phase,
            "tricks_won": self.game.tricks_won.copy(),
            "trump_suit": self.game.trump_suit,
            "current_player": self.game.current_player,
            "legal_actions": [c.index for c in self.game.get_legal_actions()] 
                            if self.game.current_player == self.agent_player else [],
        }
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """
        Reset the environment to start a new game.
        
        Args:
            seed: Random seed
            options: Additional options (unused)
            
        Returns:
            Tuple of (observation, info)
        """
        super().reset(seed=seed)
        
        if seed is not None:
            self._np_random = np.random.default_rng(seed)
        elif self._np_random is None:
            self._np_random = np.random.default_rng()
        
        # Create new game - dealer rotates through players
        dealer = Player(self._np_random.integers(0, 4))
        self.game = GameState(dealer=dealer, seed=int(self._np_random.integers(0, 2**31)))
        
        # Trump selection phase - have the trump selector pick trump
        trump_selector = self.game.trump_selector
        if trump_selector == self.agent_player:
            # Agent picks trump - for now, choose the suit with most cards
            hand = list(self.game.hands[self.agent_player].cards)
            suit_counts = {s: sum(1 for c in hand if c.suit == s) for s in Suit}
            best_suit = max(suit_counts, key=suit_counts.get)
            self.game.select_trump(best_suit)
        else:
            # Opponent picks trump
            opponent_hand = list(self.game.hands[trump_selector].cards)
            suit_counts = {s: sum(1 for c in opponent_hand if c.suit == s) for s in Suit}
            best_suit = max(suit_counts, key=suit_counts.get)
            self.game.select_trump(best_suit)
        
        # Play until it's the agent's turn
        self._play_opponents_until_agent_turn()
        
        return self._get_observation(), self._get_info()
    
    def _play_opponents_until_agent_turn(self) -> Tuple[float, bool]:
        """
        Play opponent turns until it's the agent's turn or game ends.
        
        Returns:
            Tuple of (reward_accumulated, game_over)
        """
        reward = 0.0
        my_partnership = get_partnership(self.agent_player)
        
        while (not self.game.is_hand_complete and 
               self.game.current_player != self.agent_player):
            
            current_player = self.game.current_player
            obs = self.game.get_player_observation(current_player)
            legal_actions = obs["legal_actions"]
            
            # Get opponent's action
            card = self.opponent_policy(obs, legal_actions)
            
            # Play the card
            trick_complete, winner = self.game.play_card(current_player, card)
            
            if trick_complete:
                winner_partnership = get_partnership(winner)
                if winner_partnership == my_partnership:
                    reward += 1.0  # Our side won
                else:
                    reward -= 1.0  # Opponents won
        
        return reward, self.game.is_hand_complete
    
    def step(self, action: int) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        """
        Take an action (play a card).
        
        Args:
            action: Card index (0-51) to play
            
        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        if self.game is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        
        if self.game.is_hand_complete:
            raise RuntimeError("Game is already complete. Call reset() to start a new game.")
        
        if self.game.current_player != self.agent_player:
            raise RuntimeError(f"Not agent's turn. Current player: {self.game.current_player}")
        
        # Convert action to card
        card = Card.from_index(action)
        
        # Verify it's a legal action
        legal_actions = self.game.get_legal_actions()
        if card not in legal_actions:
            # Invalid action - return large negative reward
            return self._get_observation(), -10.0, True, False, self._get_info()
        
        # Play the card
        my_partnership = get_partnership(self.agent_player)
        reward = 0.0
        
        trick_complete, winner = self.game.play_card(self.agent_player, card)
        
        if trick_complete:
            winner_partnership = get_partnership(winner)
            if winner_partnership == my_partnership:
                reward += 1.0
            else:
                reward -= 1.0
        
        # Check if game is complete
        terminated = self.game.is_hand_complete
        
        if terminated:
            winning_partnership = self.game.winning_partnership
            if winning_partnership == my_partnership:
                reward += 10.0  # Won the hand
            else:
                reward -= 10.0  # Lost the hand
        else:
            # Play opponent turns
            opponent_reward, game_over = self._play_opponents_until_agent_turn()
            reward += opponent_reward
            terminated = game_over
            
            if terminated:
                winning_partnership = self.game.winning_partnership
                if winning_partnership == my_partnership:
                    reward += 10.0
                else:
                    reward -= 10.0
        
        return self._get_observation(), reward, terminated, False, self._get_info()
    
    def render(self) -> Optional[str]:
        """Render the current game state."""
        if self.render_mode is None:
            return None
        
        output = str(self.game)
        
        if self.render_mode == "human":
            print(output)
        
        return output
    
    def close(self):
        """Clean up resources."""
        pass


def make_env(
    agent_player: Player = Player.SOUTH,
    opponent_policy: Optional[Callable] = None,
    seed: Optional[int] = None,
) -> CourtPieceEnv:
    """
    Factory function to create a Court Piece environment.
    
    Args:
        agent_player: Which player position the agent controls
        opponent_policy: Policy function for opponents
        seed: Random seed
        
    Returns:
        Configured CourtPieceEnv
    """
    return CourtPieceEnv(
        agent_player=agent_player,
        opponent_policy=opponent_policy,
        seed=seed,
    )

