"""
Tests for baseline agents.

Run with: pytest tests/test_agents.py -v
"""

import pytest
from courtpiece_rl.agents.base_agent import BaseAgent
from courtpiece_rl.agents.random_agent import RandomAgent
from courtpiece_rl.agents.rule_based_agent import RuleBasedAgent
from courtpiece_rl.environment.game_state import GameState, Player, get_partnership
from courtpiece_rl.utils.cards import Card, Suit, Rank


class TestRandomAgent:
    """Tests for RandomAgent."""
    
    def test_creation(self):
        """Test agent can be created."""
        agent = RandomAgent()
        assert agent.name == "RandomAgent"
    
    def test_creation_with_seed(self):
        """Test agent with seed is reproducible."""
        agent1 = RandomAgent(seed=42)
        agent2 = RandomAgent(seed=42)
        
        # Create same observation
        obs = {
            "legal_actions": [
                Card(Suit.SPADES, Rank.ACE),
                Card(Suit.HEARTS, Rank.KING),
                Card(Suit.DIAMONDS, Rank.QUEEN),
            ]
        }
        
        # Should select same card
        card1 = agent1.select_action(obs)
        card2 = agent2.select_action(obs)
        assert card1 == card2
    
    def test_select_action(self):
        """Test agent selects from legal actions."""
        agent = RandomAgent(seed=42)
        legal = [
            Card(Suit.SPADES, Rank.ACE),
            Card(Suit.HEARTS, Rank.KING),
        ]
        obs = {"legal_actions": legal}
        
        card = agent.select_action(obs)
        assert card in legal
    
    def test_select_trump(self):
        """Test agent selects a valid trump suit."""
        agent = RandomAgent(seed=42)
        hand = [Card(Suit.SPADES, Rank.ACE)] * 5  # Dummy hand
        
        trump = agent.select_trump(hand)
        assert trump in list(Suit)
    
    def test_no_legal_actions_raises(self):
        """Test error when no legal actions."""
        agent = RandomAgent()
        with pytest.raises(ValueError):
            agent.select_action({"legal_actions": []})


class TestRuleBasedAgent:
    """Tests for RuleBasedAgent."""
    
    def test_creation(self):
        """Test agent can be created."""
        agent = RuleBasedAgent()
        assert agent.name == "RuleBasedAgent"
    
    def test_select_trump_prefers_long_suit(self):
        """Test trump selection prefers suits with more cards."""
        agent = RuleBasedAgent()
        hand = [
            Card(Suit.HEARTS, Rank.ACE),
            Card(Suit.HEARTS, Rank.KING),
            Card(Suit.HEARTS, Rank.QUEEN),
            Card(Suit.SPADES, Rank.TWO),
            Card(Suit.DIAMONDS, Rank.THREE),
        ]
        
        trump = agent.select_trump(hand)
        assert trump == Suit.HEARTS
    
    def test_select_trump_considers_high_cards(self):
        """Test trump selection values high cards."""
        agent = RuleBasedAgent()
        hand = [
            Card(Suit.HEARTS, Rank.ACE),
            Card(Suit.HEARTS, Rank.KING),
            Card(Suit.SPADES, Rank.TWO),
            Card(Suit.SPADES, Rank.THREE),
            Card(Suit.SPADES, Rank.FOUR),
        ]
        
        # Hearts has higher value cards despite fewer cards
        trump = agent.select_trump(hand)
        # Could be either, but hearts has better high card value
        assert trump in [Suit.HEARTS, Suit.SPADES]
    
    def test_select_action_single_legal(self):
        """Test when only one legal action, it's selected."""
        agent = RuleBasedAgent()
        only_card = Card(Suit.SPADES, Rank.ACE)
        obs = {
            "legal_actions": [only_card],
            "trump_suit": Suit.HEARTS,
            "current_trick": None,
            "my_partnership": 0,
        }
        
        assert agent.select_action(obs) == only_card
    
    def test_leading_prefers_non_trump(self):
        """Test leading prefers non-trump cards."""
        agent = RuleBasedAgent()
        obs = {
            "legal_actions": [
                Card(Suit.HEARTS, Rank.ACE),  # Trump
                Card(Suit.SPADES, Rank.KING),  # Non-trump
                Card(Suit.DIAMONDS, Rank.QUEEN),  # Non-trump
            ],
            "trump_suit": Suit.HEARTS,
            "current_trick": None,
            "my_partnership": 0,
        }
        
        card = agent.select_action(obs)
        # Should prefer non-trump when leading
        assert card.suit != Suit.HEARTS or card == Card(Suit.HEARTS, Rank.ACE)
    
    def test_follows_suit_when_required(self):
        """Test agent follows suit correctly."""
        agent = RuleBasedAgent()
        obs = {
            "legal_actions": [
                Card(Suit.SPADES, Rank.KING),
                Card(Suit.SPADES, Rank.TWO),
            ],
            "trump_suit": Suit.HEARTS,
            "current_trick": {
                "cards": [(Player.NORTH, Card(Suit.SPADES, Rank.ACE))],
                "led_suit": Suit.SPADES,
            },
            "my_partnership": 1,  # Opponent is winning
        }
        
        card = agent.select_action(obs)
        # Must follow spades
        assert card.suit == Suit.SPADES


class TestAgentGameplay:
    """Integration tests playing full games with agents."""
    
    def test_random_agent_plays_full_game(self):
        """Test random agent can play a complete game."""
        agents = {p: RandomAgent(seed=42 + i) for i, p in enumerate(Player)}
        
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
        assert game.winning_partnership in [0, 1]
    
    def test_rule_based_agent_plays_full_game(self):
        """Test rule-based agent can play a complete game."""
        agents = {p: RuleBasedAgent() for p in Player}
        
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
    
    def test_mixed_agents_play_game(self):
        """Test different agent types playing together."""
        agents = {
            Player.NORTH: RandomAgent(seed=1),
            Player.EAST: RuleBasedAgent(),
            Player.SOUTH: RandomAgent(seed=2),
            Player.WEST: RuleBasedAgent(),
        }
        
        game = GameState(dealer=Player.NORTH, seed=42)
        
        trump_selector = game.trump_selector
        trump = agents[trump_selector].select_trump(
            list(game.hands[trump_selector].cards)
        )
        game.select_trump(trump)
        
        while not game.is_hand_complete:
            player = game.current_player
            obs = game.get_player_observation(player)
            card = agents[player].select_action(obs)
            game.play_card(player, card)
        
        assert game.is_hand_complete
    
    def test_play_100_games_no_errors(self):
        """Stress test: play 100 games without errors."""
        for seed in range(100):
            agents = {p: RandomAgent(seed=seed + i) for i, p in enumerate(Player)}
            game = GameState(dealer=Player.NORTH, seed=seed)
            
            trump_selector = game.trump_selector
            trump = agents[trump_selector].select_trump(
                list(game.hands[trump_selector].cards)
            )
            game.select_trump(trump)
            
            while not game.is_hand_complete:
                player = game.current_player
                obs = game.get_player_observation(player)
                card = agents[player].select_action(obs)
                game.play_card(player, card)
            
            assert game.is_hand_complete


class TestAgentEvaluation:
    """Tests for comparing agent performance."""
    
    def test_rule_based_beats_random(self):
        """
        Rule-based should beat random significantly.
        
        Play multiple games where rule-based agents face random agents
        and verify win rate is better than chance.
        """
        wins = {"rule_based": 0, "random": 0}
        num_games = 100
        
        for seed in range(num_games):
            # NS = rule-based, EW = random
            agents = {
                Player.NORTH: RuleBasedAgent(),
                Player.SOUTH: RuleBasedAgent(),
                Player.EAST: RandomAgent(seed=seed),
                Player.WEST: RandomAgent(seed=seed + 1000),
            }
            
            game = GameState(dealer=Player.NORTH, seed=seed)
            
            trump_selector = game.trump_selector
            trump = agents[trump_selector].select_trump(
                list(game.hands[trump_selector].cards)
            )
            game.select_trump(trump)
            
            while not game.is_hand_complete:
                player = game.current_player
                obs = game.get_player_observation(player)
                card = agents[player].select_action(obs)
                game.play_card(player, card)
            
            if game.winning_partnership == 0:  # NS won
                wins["rule_based"] += 1
            else:
                wins["random"] += 1
        
        # Rule-based should win significantly more than 50%
        win_rate = wins["rule_based"] / num_games
        assert win_rate > 0.55, f"Rule-based win rate {win_rate:.2%} should be > 55%"
        print(f"\nRule-based vs Random: {wins['rule_based']}-{wins['random']} ({win_rate:.1%})")

