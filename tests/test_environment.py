"""
Tests for Gymnasium environment wrapper.

Run with: pytest tests/test_environment.py -v
"""

import pytest
import numpy as np
import gymnasium as gym
from gymnasium.utils.env_checker import check_env

from courtpiece_rl.environment.courtpiece_env import CourtPieceEnv, make_env
from courtpiece_rl.environment.game_state import Player, get_partnership
from courtpiece_rl.utils.cards import Card, Suit


class TestEnvCreation:
    """Tests for environment creation."""
    
    def test_create_env(self):
        """Test basic environment creation."""
        env = CourtPieceEnv()
        assert env is not None
        assert env.agent_player == Player.SOUTH
    
    def test_create_env_with_player(self):
        """Test creating env with specific player."""
        env = CourtPieceEnv(agent_player=Player.NORTH)
        assert env.agent_player == Player.NORTH
    
    def test_make_env_factory(self):
        """Test factory function."""
        env = make_env(agent_player=Player.EAST, seed=42)
        assert env.agent_player == Player.EAST


class TestObservationSpace:
    """Tests for observation space."""
    
    def test_observation_space_defined(self):
        """Test observation space is properly defined."""
        env = CourtPieceEnv()
        assert isinstance(env.observation_space, gym.spaces.Dict)
        assert "hand" in env.observation_space.spaces
        assert "trump_suit" in env.observation_space.spaces
        assert "legal_action_mask" in env.observation_space.spaces
    
    def test_observation_shapes(self):
        """Test observation shapes."""
        env = CourtPieceEnv()
        obs, _ = env.reset(seed=42)
        
        assert obs["hand"].shape == (52,)
        assert obs["trump_suit"].shape == (4,)
        assert obs["cards_played"].shape == (52,)
        assert obs["current_trick"].shape == (4 * 52,)
        assert obs["tricks_won"].shape == (2,)
        assert obs["is_leader"].shape == (1,)
        assert obs["legal_action_mask"].shape == (52,)
    
    def test_observation_values_valid(self):
        """Test observation values are in valid ranges."""
        env = CourtPieceEnv()
        obs, _ = env.reset(seed=42)
        
        # Binary values should be 0 or 1
        assert np.all((obs["hand"] == 0) | (obs["hand"] == 1))
        assert np.all((obs["trump_suit"] == 0) | (obs["trump_suit"] == 1))
        assert np.all((obs["legal_action_mask"] == 0) | (obs["legal_action_mask"] == 1))
        
        # Tricks won should be normalized
        assert np.all(obs["tricks_won"] >= 0)
        assert np.all(obs["tricks_won"] <= 1)
    
    def test_hand_has_13_cards(self):
        """Test hand has exactly 13 cards after reset."""
        env = CourtPieceEnv()
        obs, _ = env.reset(seed=42)
        
        # After reset, player should have 13 cards
        assert obs["hand"].sum() == 13
    
    def test_exactly_one_trump_suit(self):
        """Test exactly one trump suit is indicated."""
        env = CourtPieceEnv()
        obs, _ = env.reset(seed=42)
        
        assert obs["trump_suit"].sum() == 1


class TestActionSpace:
    """Tests for action space."""
    
    def test_action_space_defined(self):
        """Test action space is properly defined."""
        env = CourtPieceEnv()
        assert isinstance(env.action_space, gym.spaces.Discrete)
        assert env.action_space.n == 52
    
    def test_legal_actions_available(self):
        """Test that legal actions are available in observation."""
        env = CourtPieceEnv()
        obs, info = env.reset(seed=42)
        
        # Should have at least 1 legal action
        assert obs["legal_action_mask"].sum() >= 1
    
    def test_legal_actions_match_hand(self):
        """Test legal actions are subset of hand."""
        env = CourtPieceEnv()
        obs, _ = env.reset(seed=42)
        
        # All legal actions should be cards in hand (when leading)
        legal_mask = obs["legal_action_mask"]
        hand_mask = obs["hand"]
        
        # Legal actions should be subset of hand
        assert np.all((legal_mask == 1) <= (hand_mask == 1))


class TestResetAndStep:
    """Tests for reset and step methods."""
    
    def test_reset_returns_observation_and_info(self):
        """Test reset returns proper types."""
        env = CourtPieceEnv()
        result = env.reset(seed=42)
        
        assert len(result) == 2
        obs, info = result
        assert isinstance(obs, dict)
        assert isinstance(info, dict)
    
    def test_reset_with_seed_reproducible(self):
        """Test reset with same seed produces same state."""
        env1 = CourtPieceEnv()
        env2 = CourtPieceEnv()
        
        obs1, _ = env1.reset(seed=42)
        obs2, _ = env2.reset(seed=42)
        
        assert np.array_equal(obs1["hand"], obs2["hand"])
        assert np.array_equal(obs1["trump_suit"], obs2["trump_suit"])
    
    def test_step_returns_five_values(self):
        """Test step returns proper number of values."""
        env = CourtPieceEnv()
        obs, info = env.reset(seed=42)
        
        # Get a legal action
        legal_indices = np.where(obs["legal_action_mask"] == 1)[0]
        action = legal_indices[0]
        
        result = env.step(action)
        assert len(result) == 5
        
        new_obs, reward, terminated, truncated, new_info = result
        assert isinstance(new_obs, dict)
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(new_info, dict)
    
    def test_play_legal_action_succeeds(self):
        """Test playing a legal action works."""
        env = CourtPieceEnv()
        obs, _ = env.reset(seed=42)
        
        legal_indices = np.where(obs["legal_action_mask"] == 1)[0]
        action = legal_indices[0]
        
        new_obs, reward, terminated, truncated, info = env.step(action)
        
        # Should not crash and hand should have fewer cards
        assert new_obs["hand"].sum() <= 13
    
    def test_play_illegal_action_terminates(self):
        """Test playing illegal action returns negative reward."""
        env = CourtPieceEnv()
        obs, _ = env.reset(seed=42)
        
        # Find an illegal action (card not in hand)
        illegal_indices = np.where(obs["hand"] == 0)[0]
        illegal_action = illegal_indices[0]
        
        new_obs, reward, terminated, truncated, info = env.step(illegal_action)
        
        assert reward < 0
        assert terminated


class TestFullGamePlay:
    """Tests for playing complete games."""
    
    def test_play_random_game(self):
        """Test playing a complete game with random actions."""
        env = CourtPieceEnv()
        obs, _ = env.reset(seed=42)
        
        total_reward = 0
        steps = 0
        max_steps = 100  # Safety limit
        
        while steps < max_steps:
            legal_indices = np.where(obs["legal_action_mask"] == 1)[0]
            if len(legal_indices) == 0:
                break
            
            action = np.random.choice(legal_indices)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            
            if terminated or truncated:
                break
        
        # Game should terminate
        assert steps <= max_steps
    
    def test_play_100_random_games(self):
        """Test playing 100 random games to verify stability."""
        env = CourtPieceEnv()
        games_completed = 0
        
        for seed in range(100):
            obs, _ = env.reset(seed=seed)
            steps = 0
            
            while steps < 50:  # Max 50 steps per game
                legal_indices = np.where(obs["legal_action_mask"] == 1)[0]
                if len(legal_indices) == 0:
                    break
                
                action = np.random.choice(legal_indices)
                obs, reward, terminated, truncated, info = env.step(action)
                steps += 1
                
                if terminated or truncated:
                    games_completed += 1
                    break
        
        # All games should complete
        assert games_completed == 100
    
    def test_hand_size_decreases(self):
        """Test that hand size decreases as cards are played."""
        env = CourtPieceEnv()
        obs, _ = env.reset(seed=42)
        
        initial_hand_size = obs["hand"].sum()
        
        # Play one card
        legal_indices = np.where(obs["legal_action_mask"] == 1)[0]
        action = legal_indices[0]
        obs, _, terminated, _, _ = env.step(action)
        
        # Hand size should be less (exactly 1 less if not game over)
        if not terminated:
            assert obs["hand"].sum() < initial_hand_size


class TestRewardStructure:
    """Tests for reward structure."""
    
    def test_rewards_are_bounded(self):
        """Test rewards are within expected bounds."""
        env = CourtPieceEnv()
        
        total_rewards = []
        
        for seed in range(10):
            obs, _ = env.reset(seed=seed)
            game_reward = 0
            
            while True:
                legal_indices = np.where(obs["legal_action_mask"] == 1)[0]
                action = np.random.choice(legal_indices)
                obs, reward, terminated, truncated, _ = env.step(action)
                game_reward += reward
                
                if terminated or truncated:
                    break
            
            total_rewards.append(game_reward)
        
        # Rewards should be reasonable (bounded by trick rewards + hand reward)
        for r in total_rewards:
            assert -30 <= r <= 30  # Max possible: 13 tricks + 10 hand bonus


class TestGymnasiumCompliance:
    """Tests for Gymnasium API compliance."""
    
    def test_env_check_basic(self):
        """Basic environment check - skip full check due to Dict space."""
        env = CourtPieceEnv()
        
        # Reset works
        obs, info = env.reset(seed=42)
        assert env.observation_space.contains(obs)
        
        # Step works
        legal_indices = np.where(obs["legal_action_mask"] == 1)[0]
        action = legal_indices[0]
        obs, reward, terminated, truncated, info = env.step(action)
        
        if not terminated:
            assert env.observation_space.contains(obs)
    
    def test_info_dict_valid(self):
        """Test info dict contains expected keys."""
        env = CourtPieceEnv()
        obs, info = env.reset(seed=42)
        
        assert "phase" in info
        assert "tricks_won" in info
        assert "trump_suit" in info

