"""
Tests for DQN network, agent, and training components.

Run with: pytest tests/test_dqn.py -v
"""

import pytest
import torch
import numpy as np

from courtpiece_rl.models.dqn_network import (
    DQNNetwork, create_state_tensor, create_action_mask
)
from courtpiece_rl.training.replay_buffer import ReplayBuffer, PrioritizedReplayBuffer
from courtpiece_rl.agents.dqn_agent import DQNAgent
from courtpiece_rl.environment.game_state import GameState, Player
from courtpiece_rl.utils.cards import Card, Suit, Rank


class TestDQNNetwork:
    """Tests for DQN neural network."""
    
    def test_network_creation(self):
        """Test network can be created."""
        net = DQNNetwork()
        assert net is not None
    
    def test_network_forward(self):
        """Test forward pass."""
        net = DQNNetwork()
        batch_size = 4
        
        state = torch.randn(batch_size, DQNNetwork.TOTAL_STATE_DIM)
        q_values = net(state)
        
        assert q_values.shape == (batch_size, 52)
    
    def test_network_with_action_mask(self):
        """Test action masking."""
        net = DQNNetwork()
        
        state = torch.randn(1, DQNNetwork.TOTAL_STATE_DIM)
        
        # Only first 5 actions are legal
        mask = torch.zeros(1, 52)
        mask[0, :5] = 1
        
        q_values = net(state, mask)
        
        # Illegal actions should be -inf
        assert torch.all(torch.isinf(q_values[0, 5:]))
        # Legal actions should be finite
        assert torch.all(torch.isfinite(q_values[0, :5]))
    
    def test_dueling_network(self):
        """Test dueling architecture."""
        net = DQNNetwork(dueling=True)
        
        state = torch.randn(4, DQNNetwork.TOTAL_STATE_DIM)
        q_values = net(state)
        
        assert q_values.shape == (4, 52)
    
    def test_get_action_greedy(self):
        """Test greedy action selection."""
        net = DQNNetwork()
        
        state = torch.randn(1, DQNNetwork.TOTAL_STATE_DIM)
        mask = torch.ones(1, 52)
        
        action, q_value = net.get_action(state, mask, epsilon=0.0)
        
        assert 0 <= action < 52
        assert isinstance(q_value, float)
    
    def test_get_action_exploration(self):
        """Test random exploration."""
        net = DQNNetwork()
        
        state = torch.randn(1, DQNNetwork.TOTAL_STATE_DIM)
        
        # Only 3 legal actions
        mask = torch.zeros(1, 52)
        mask[0, [10, 20, 30]] = 1
        
        # With epsilon=1.0, always random
        actions = set()
        for _ in range(100):
            action, _ = net.get_action(state, mask, epsilon=1.0)
            actions.add(action)
            assert action in [10, 20, 30]
        
        # Should explore all options
        assert len(actions) >= 2


class TestReplayBuffer:
    """Tests for replay buffer."""
    
    def test_buffer_creation(self):
        """Test buffer can be created."""
        buffer = ReplayBuffer(capacity=1000)
        assert len(buffer) == 0
    
    def test_push_and_sample(self):
        """Test pushing and sampling."""
        buffer = ReplayBuffer(capacity=100, seed=42)
        
        # Push some transitions
        for i in range(50):
            buffer.push(
                state=np.zeros(100),
                action=i % 52,
                reward=1.0,
                next_state=np.zeros(100),
                done=False,
                action_mask=np.ones(52),
                next_action_mask=np.ones(52),
            )
        
        assert len(buffer) == 50
        
        # Sample
        batch = buffer.sample(16)
        states, actions, rewards, next_states, dones, masks, next_masks = batch
        
        assert states.shape == (16, 100)
        assert actions.shape == (16,)
        assert rewards.shape == (16,)
    
    def test_buffer_overflow(self):
        """Test buffer handles overflow correctly."""
        buffer = ReplayBuffer(capacity=10)
        
        for i in range(20):
            buffer.push(
                state=np.full(10, i),
                action=0, reward=0, done=False,
                next_state=np.zeros(10),
                action_mask=np.ones(52),
                next_action_mask=np.ones(52),
            )
        
        assert len(buffer) == 10
    
    def test_is_ready(self):
        """Test readiness check."""
        buffer = ReplayBuffer(capacity=100)
        
        assert not buffer.is_ready(32)
        
        for i in range(50):
            buffer.push(
                state=np.zeros(10), action=0, reward=0,
                next_state=np.zeros(10), done=False,
                action_mask=np.ones(52), next_action_mask=np.ones(52),
            )
        
        assert buffer.is_ready(32)
        assert not buffer.is_ready(100)


class TestDQNAgent:
    """Tests for DQN agent."""
    
    def test_agent_creation(self):
        """Test agent can be created."""
        agent = DQNAgent(device="cpu")
        assert agent is not None
        assert agent.device == torch.device("cpu")
    
    def test_select_action(self):
        """Test action selection."""
        agent = DQNAgent(device="cpu")
        
        # Create a mock observation
        obs = {
            "hand": np.zeros(52),
            "trump_suit": np.array([1, 0, 0, 0]),
            "cards_played": np.zeros(52),
            "current_trick": np.zeros(4 * 52),
            "tricks_won": np.array([0.0, 0.0]),
            "is_leader": np.array([1]),
            "legal_action_mask": np.zeros(52),
            "legal_actions": [],
        }
        
        # Set some legal actions
        obs["legal_action_mask"][[0, 10, 20]] = 1
        
        from courtpiece_rl.utils.cards import Card
        obs["legal_actions"] = [Card.from_index(i) for i in [0, 10, 20]]
        
        card = agent.select_action(obs)
        assert card.index in [0, 10, 20]
    
    def test_select_trump(self):
        """Test trump selection."""
        agent = DQNAgent(device="cpu")
        
        from courtpiece_rl.utils.cards import Card, Suit, Rank
        hand = [
            Card(Suit.HEARTS, Rank.ACE),
            Card(Suit.HEARTS, Rank.KING),
            Card(Suit.SPADES, Rank.TWO),
            Card(Suit.DIAMONDS, Rank.THREE),
            Card(Suit.CLUBS, Rank.FOUR),
        ]
        
        trump = agent.select_trump(hand)
        assert trump in list(Suit)
    
    def test_store_transition(self):
        """Test transition storage."""
        agent = DQNAgent(device="cpu")
        
        obs = {
            "hand": np.zeros(52),
            "trump_suit": np.array([1, 0, 0, 0]),
            "cards_played": np.zeros(52),
            "current_trick": np.zeros(4 * 52),
            "tricks_won": np.array([0.0, 0.0]),
            "is_leader": np.array([1]),
            "legal_action_mask": np.ones(52),
            "legal_actions": [Card.from_index(i) for i in range(52)],
        }
        
        # Select action (stores state internally)
        agent.select_action(obs)
        
        # Store transition
        agent.store_transition(1.0, obs, done=False)
        
        assert len(agent.replay_buffer) == 1
    
    def test_train_step(self):
        """Test training step."""
        agent = DQNAgent(device="cpu", batch_size=8)
        
        obs = {
            "hand": np.zeros(52),
            "trump_suit": np.array([1, 0, 0, 0]),
            "cards_played": np.zeros(52),
            "current_trick": np.zeros(4 * 52),
            "tricks_won": np.array([0.0, 0.0]),
            "is_leader": np.array([1]),
            "legal_action_mask": np.ones(52),
        }
        
        from courtpiece_rl.utils.cards import Card
        obs["legal_actions"] = [Card.from_index(i) for i in range(52)]
        
        # Fill buffer
        for _ in range(20):
            agent.select_action(obs)
            agent.store_transition(1.0, obs, done=False)
        
        # Train
        loss = agent.train_step()
        assert loss is not None
        assert loss >= 0
    
    def test_save_load(self, tmp_path):
        """Test saving and loading agent."""
        agent = DQNAgent(device="cpu")
        
        # Train a bit to change weights
        obs = {
            "hand": np.zeros(52),
            "trump_suit": np.array([1, 0, 0, 0]),
            "cards_played": np.zeros(52),
            "current_trick": np.zeros(4 * 52),
            "tricks_won": np.array([0.0, 0.0]),
            "is_leader": np.array([1]),
            "legal_action_mask": np.ones(52),
        }
        from courtpiece_rl.utils.cards import Card
        obs["legal_actions"] = [Card.from_index(i) for i in range(52)]
        
        for _ in range(100):
            agent.select_action(obs)
            agent.store_transition(1.0, obs, done=False)
        agent.train_step()
        
        # Save
        save_path = tmp_path / "test_agent.pt"
        agent.save(str(save_path))
        
        # Create new agent and load
        agent2 = DQNAgent(device="cpu")
        agent2.load(str(save_path))
        
        # Check weights match
        for p1, p2 in zip(agent.policy_net.parameters(), 
                         agent2.policy_net.parameters()):
            assert torch.allclose(p1, p2)


class TestDQNIntegration:
    """Integration tests for DQN with full game."""
    
    def test_dqn_plays_game(self):
        """Test DQN agent can play a complete game."""
        agent = DQNAgent(device="cpu", epsilon_start=1.0)
        
        from courtpiece_rl.agents.random_agent import RandomAgent
        
        agents = {
            Player.NORTH: agent,
            Player.SOUTH: agent,
            Player.EAST: RandomAgent(seed=42),
            Player.WEST: RandomAgent(seed=43),
        }
        
        game = GameState(dealer=Player.NORTH, seed=42)
        
        # Trump selection
        trump_selector = game.trump_selector
        trump = agents[trump_selector].select_trump(
            list(game.hands[trump_selector].cards)
        )
        game.select_trump(trump)
        
        # Play game
        while not game.is_hand_complete:
            player = game.current_player
            obs = game.get_player_observation(player)
            card = agents[player].select_action(obs)
            game.play_card(player, card)
        
        assert game.is_hand_complete
    
    def test_dqn_trains_from_games(self):
        """Test DQN learns from playing games."""
        agent = DQNAgent(
            device="cpu",
            epsilon_start=1.0,
            batch_size=16,
        )
        
        from courtpiece_rl.agents.random_agent import RandomAgent
        
        # Play a few games to fill buffer
        for seed in range(5):
            agents = {
                Player.NORTH: agent,
                Player.SOUTH: agent,
                Player.EAST: RandomAgent(seed=seed),
                Player.WEST: RandomAgent(seed=seed + 100),
            }
            
            game = GameState(dealer=Player.NORTH, seed=seed)
            trump = agents[game.trump_selector].select_trump(
                list(game.hands[game.trump_selector].cards)
            )
            game.select_trump(trump)
            
            while not game.is_hand_complete:
                player = game.current_player
                obs = game.get_player_observation(player)
                card = agents[player].select_action(obs)
                
                trick_complete, _ = game.play_card(player, card)
                
                # Store transitions for DQN agent
                if player in [Player.NORTH, Player.SOUTH]:
                    next_obs = game.get_player_observation(player)
                    reward = 1.0 if trick_complete else 0.0
                    agent.store_transition(reward, next_obs, game.is_hand_complete)
        
        # Should have collected some transitions
        assert len(agent.replay_buffer) > 0
        
        # Should be able to train
        loss = agent.train_step()
        assert loss is not None

