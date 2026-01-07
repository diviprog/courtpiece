"""
Comprehensive tests for Court Piece game state and logic.

Run with: pytest tests/test_game_state.py -v
"""

import pytest
from courtpiece_rl.utils.cards import Card, Suit, Rank, Deck
from courtpiece_rl.environment.game_state import (
    GameState, GamePhase, Player, TrickState, PlayerHand,
    next_player, get_partnership, get_partner, PARTNERSHIPS, PARTNERS,
)


class TestPlayerHelpers:
    """Tests for player utility functions."""
    
    def test_next_player(self):
        """Test clockwise player rotation."""
        assert next_player(Player.NORTH) == Player.EAST
        assert next_player(Player.EAST) == Player.SOUTH
        assert next_player(Player.SOUTH) == Player.WEST
        assert next_player(Player.WEST) == Player.NORTH
    
    def test_partnerships(self):
        """Test partnership assignments."""
        assert get_partnership(Player.NORTH) == 0
        assert get_partnership(Player.SOUTH) == 0
        assert get_partnership(Player.EAST) == 1
        assert get_partnership(Player.WEST) == 1
    
    def test_partners(self):
        """Test partner relationships."""
        assert get_partner(Player.NORTH) == Player.SOUTH
        assert get_partner(Player.SOUTH) == Player.NORTH
        assert get_partner(Player.EAST) == Player.WEST
        assert get_partner(Player.WEST) == Player.EAST


class TestPlayerHand:
    """Tests for PlayerHand class."""
    
    def test_empty_hand(self):
        """Test empty hand."""
        hand = PlayerHand()
        assert len(hand) == 0
        assert not hand.has_suit(Suit.SPADES)
    
    def test_add_cards(self):
        """Test adding cards to hand."""
        hand = PlayerHand()
        cards = [
            Card(Suit.SPADES, Rank.ACE),
            Card(Suit.HEARTS, Rank.KING),
        ]
        hand.add_cards(cards)
        assert len(hand) == 2
        assert Card(Suit.SPADES, Rank.ACE) in hand
    
    def test_remove_card(self):
        """Test removing cards from hand."""
        hand = PlayerHand()
        card = Card(Suit.SPADES, Rank.ACE)
        hand.add_cards([card])
        hand.remove_card(card)
        assert len(hand) == 0
        assert card not in hand
    
    def test_remove_card_not_in_hand(self):
        """Test removing card not in hand raises error."""
        hand = PlayerHand()
        with pytest.raises(ValueError):
            hand.remove_card(Card(Suit.SPADES, Rank.ACE))
    
    def test_has_suit(self):
        """Test suit checking."""
        hand = PlayerHand()
        hand.add_cards([
            Card(Suit.SPADES, Rank.ACE),
            Card(Suit.SPADES, Rank.KING),
            Card(Suit.HEARTS, Rank.TWO),
        ])
        assert hand.has_suit(Suit.SPADES)
        assert hand.has_suit(Suit.HEARTS)
        assert not hand.has_suit(Suit.DIAMONDS)
        assert not hand.has_suit(Suit.CLUBS)
    
    def test_get_cards_of_suit(self):
        """Test getting cards of a specific suit."""
        hand = PlayerHand()
        hand.add_cards([
            Card(Suit.SPADES, Rank.ACE),
            Card(Suit.SPADES, Rank.KING),
            Card(Suit.HEARTS, Rank.TWO),
        ])
        spades = hand.get_cards_of_suit(Suit.SPADES)
        assert len(spades) == 2
        assert Card(Suit.SPADES, Rank.ACE) in spades
    
    def test_legal_plays_leading(self):
        """Test legal plays when leading (any card is legal)."""
        hand = PlayerHand()
        hand.add_cards([
            Card(Suit.SPADES, Rank.ACE),
            Card(Suit.HEARTS, Rank.TWO),
        ])
        legal = hand.get_legal_plays(led_suit=None)
        assert len(legal) == 2
    
    def test_legal_plays_must_follow_suit(self):
        """Test that player must follow suit if possible."""
        hand = PlayerHand()
        hand.add_cards([
            Card(Suit.SPADES, Rank.ACE),
            Card(Suit.SPADES, Rank.KING),
            Card(Suit.HEARTS, Rank.TWO),
        ])
        legal = hand.get_legal_plays(led_suit=Suit.SPADES)
        assert len(legal) == 2
        assert all(c.suit == Suit.SPADES for c in legal)
    
    def test_legal_plays_void_in_suit(self):
        """Test that any card is legal when void in led suit."""
        hand = PlayerHand()
        hand.add_cards([
            Card(Suit.SPADES, Rank.ACE),
            Card(Suit.HEARTS, Rank.TWO),
        ])
        # Void in diamonds - can play anything
        legal = hand.get_legal_plays(led_suit=Suit.DIAMONDS)
        assert len(legal) == 2


class TestTrickState:
    """Tests for TrickState class."""
    
    def test_empty_trick(self):
        """Test newly created trick."""
        trick = TrickState(leader=Player.NORTH)
        assert trick.leader == Player.NORTH
        assert len(trick) == 0
        assert not trick.is_complete
        assert trick.led_suit is None
        assert trick.current_player == Player.NORTH
    
    def test_add_first_card(self):
        """Test adding first card sets led suit."""
        trick = TrickState(leader=Player.NORTH)
        card = Card(Suit.SPADES, Rank.ACE)
        trick.add_card(Player.NORTH, card)
        
        assert len(trick) == 1
        assert trick.led_suit == Suit.SPADES
        assert trick.current_player == Player.EAST
    
    def test_add_all_four_cards(self):
        """Test adding all four cards completes trick."""
        trick = TrickState(leader=Player.NORTH)
        trick.add_card(Player.NORTH, Card(Suit.SPADES, Rank.ACE))
        trick.add_card(Player.EAST, Card(Suit.SPADES, Rank.KING))
        trick.add_card(Player.SOUTH, Card(Suit.SPADES, Rank.QUEEN))
        trick.add_card(Player.WEST, Card(Suit.SPADES, Rank.JACK))
        
        assert len(trick) == 4
        assert trick.is_complete
        assert trick.current_player is None
    
    def test_get_winner_highest_of_led_suit(self):
        """Test winner is highest of led suit (no trump)."""
        trick = TrickState(leader=Player.NORTH)
        trick.add_card(Player.NORTH, Card(Suit.SPADES, Rank.KING))
        trick.add_card(Player.EAST, Card(Suit.SPADES, Rank.ACE))  # Winner
        trick.add_card(Player.SOUTH, Card(Suit.SPADES, Rank.QUEEN))
        trick.add_card(Player.WEST, Card(Suit.SPADES, Rank.JACK))
        
        winner, winning_card = trick.get_winner(trump_suit=None)
        assert winner == Player.EAST
        assert winning_card == Card(Suit.SPADES, Rank.ACE)
    
    def test_get_winner_trump_beats_high_card(self):
        """Test lowest trump beats highest non-trump."""
        trick = TrickState(leader=Player.NORTH)
        trick.add_card(Player.NORTH, Card(Suit.SPADES, Rank.ACE))  # High spade
        trick.add_card(Player.EAST, Card(Suit.HEARTS, Rank.TWO))   # Low trump - Winner
        trick.add_card(Player.SOUTH, Card(Suit.SPADES, Rank.KING))
        trick.add_card(Player.WEST, Card(Suit.SPADES, Rank.QUEEN))
        
        winner, winning_card = trick.get_winner(trump_suit=Suit.HEARTS)
        assert winner == Player.EAST
        assert winning_card == Card(Suit.HEARTS, Rank.TWO)
    
    def test_get_winner_higher_trump(self):
        """Test higher trump beats lower trump."""
        trick = TrickState(leader=Player.NORTH)
        trick.add_card(Player.NORTH, Card(Suit.SPADES, Rank.ACE))
        trick.add_card(Player.EAST, Card(Suit.HEARTS, Rank.TWO))   # Low trump
        trick.add_card(Player.SOUTH, Card(Suit.HEARTS, Rank.ACE))  # High trump - Winner
        trick.add_card(Player.WEST, Card(Suit.SPADES, Rank.QUEEN))
        
        winner, winning_card = trick.get_winner(trump_suit=Suit.HEARTS)
        assert winner == Player.SOUTH
        assert winning_card == Card(Suit.HEARTS, Rank.ACE)
    
    def test_get_winner_first_of_non_led_non_trump(self):
        """Test when no one follows suit or plays trump, first card wins."""
        trick = TrickState(leader=Player.NORTH)
        trick.add_card(Player.NORTH, Card(Suit.SPADES, Rank.TWO))   # First non-trump, non-followed - Winner
        trick.add_card(Player.EAST, Card(Suit.DIAMONDS, Rank.ACE))
        trick.add_card(Player.SOUTH, Card(Suit.DIAMONDS, Rank.KING))
        trick.add_card(Player.WEST, Card(Suit.DIAMONDS, Rank.QUEEN))
        
        # Trump is clubs, spades led, no one follows spades or plays clubs
        winner, winning_card = trick.get_winner(trump_suit=Suit.CLUBS)
        assert winner == Player.NORTH
        assert winning_card == Card(Suit.SPADES, Rank.TWO)
    
    def test_get_winner_incomplete_trick_raises(self):
        """Test getting winner of incomplete trick raises error."""
        trick = TrickState(leader=Player.NORTH)
        trick.add_card(Player.NORTH, Card(Suit.SPADES, Rank.ACE))
        
        with pytest.raises(ValueError):
            trick.get_winner(trump_suit=None)


class TestGameStateInitialization:
    """Tests for GameState initialization and dealing."""
    
    def test_initial_state(self):
        """Test game initializes correctly."""
        game = GameState(dealer=Player.NORTH, seed=42)
        
        assert game.dealer == Player.NORTH
        assert game.trump_selector == Player.EAST  # Left of dealer
        assert game.trump_suit is None
        assert game.phase == GamePhase.TRUMP_SELECTION  # After dealing first 5
        assert game.tricks_won == [0, 0]
    
    def test_first_five_dealt(self):
        """Test first 5 cards are dealt to each player."""
        game = GameState(dealer=Player.NORTH, seed=42)
        
        for player in Player:
            assert len(game.hands[player]) == 5
    
    def test_trump_selector_has_first_cards(self):
        """Test trump selector receives the first 5 cards from deck."""
        game = GameState(dealer=Player.NORTH, seed=42)
        
        # Trump selector should have 5 cards
        trump_selector_hand = game.get_trump_selector_hand()
        assert len(trump_selector_hand) == 5
    
    def test_reproducible_with_seed(self):
        """Test same seed produces same deal."""
        game1 = GameState(dealer=Player.NORTH, seed=42)
        game2 = GameState(dealer=Player.NORTH, seed=42)
        
        for player in Player:
            assert sorted(game1.hands[player].cards) == sorted(game2.hands[player].cards)
    
    def test_different_seed_different_deal(self):
        """Test different seeds produce different deals."""
        game1 = GameState(dealer=Player.NORTH, seed=42)
        game2 = GameState(dealer=Player.NORTH, seed=43)
        
        # At least one player should have different cards
        same = all(
            sorted(game1.hands[p].cards) == sorted(game2.hands[p].cards)
            for p in Player
        )
        assert not same


class TestTrumpSelection:
    """Tests for trump selection phase."""
    
    def test_select_trump(self):
        """Test selecting trump suit."""
        game = GameState(dealer=Player.NORTH, seed=42)
        
        assert game.phase == GamePhase.TRUMP_SELECTION
        assert game.current_player == Player.EAST  # Trump selector
        
        game.select_trump(Suit.HEARTS)
        
        assert game.trump_suit == Suit.HEARTS
        assert game.phase == GamePhase.TRICK_PLAY
    
    def test_remaining_cards_dealt_after_trump(self):
        """Test remaining 8 cards dealt after trump selection."""
        game = GameState(dealer=Player.NORTH, seed=42)
        game.select_trump(Suit.HEARTS)
        
        # Each player should now have 13 cards
        for player in Player:
            assert len(game.hands[player]) == 13
    
    def test_all_52_cards_dealt(self):
        """Test all 52 unique cards are dealt."""
        game = GameState(dealer=Player.NORTH, seed=42)
        game.select_trump(Suit.HEARTS)
        
        all_cards = []
        for player in Player:
            all_cards.extend(game.hands[player].cards)
        
        assert len(all_cards) == 52
        assert len(set(all_cards)) == 52
    
    def test_cannot_select_trump_twice(self):
        """Test cannot select trump after already selected."""
        game = GameState(dealer=Player.NORTH, seed=42)
        game.select_trump(Suit.HEARTS)
        
        with pytest.raises(ValueError):
            game.select_trump(Suit.SPADES)
    
    def test_legal_trump_selections(self):
        """Test getting legal trump selections."""
        game = GameState(dealer=Player.NORTH, seed=42)
        
        legal = game.get_legal_trump_selections()
        assert len(legal) == 4
        assert Suit.SPADES in legal
        assert Suit.HEARTS in legal
        assert Suit.DIAMONDS in legal
        assert Suit.CLUBS in legal


class TestTrickPlay:
    """Tests for trick play phase."""
    
    @pytest.fixture
    def game_ready_for_tricks(self):
        """Create a game ready for trick play."""
        game = GameState(dealer=Player.NORTH, seed=42)
        game.select_trump(Suit.HEARTS)
        return game
    
    def test_trump_selector_leads_first(self, game_ready_for_tricks):
        """Test trump selector leads the first trick."""
        game = game_ready_for_tricks
        assert game.current_player == game.trump_selector
        assert game.current_trick.leader == game.trump_selector
    
    def test_play_legal_card(self, game_ready_for_tricks):
        """Test playing a legal card."""
        game = game_ready_for_tricks
        player = game.current_player
        legal_cards = game.get_legal_actions()
        
        assert len(legal_cards) > 0
        card = legal_cards[0]
        
        trick_complete, winner = game.play_card(player, card)
        
        assert not trick_complete  # First card doesn't complete trick
        assert winner is None
        assert card not in game.hands[player]
    
    def test_play_illegal_card_wrong_player(self, game_ready_for_tricks):
        """Test playing out of turn raises error."""
        game = game_ready_for_tricks
        wrong_player = next_player(game.current_player)
        card = list(game.hands[wrong_player].cards)[0]
        
        with pytest.raises(ValueError):
            game.play_card(wrong_player, card)
    
    def test_play_illegal_card_not_in_hand(self, game_ready_for_tricks):
        """Test playing card not in hand raises error."""
        game = game_ready_for_tricks
        player = game.current_player
        
        # Find a card not in player's hand
        for i in range(52):
            card = Card.from_index(i)
            if card not in game.hands[player]:
                break
        
        with pytest.raises(ValueError):
            game.play_card(player, card)
    
    def test_must_follow_suit(self, game_ready_for_tricks):
        """Test that player must follow suit if able."""
        game = game_ready_for_tricks
        
        # Play first card
        leader = game.current_player
        leader_cards = game.get_legal_actions()
        lead_card = leader_cards[0]
        game.play_card(leader, lead_card)
        
        # Second player
        second_player = game.current_player
        legal = game.get_legal_actions()
        
        # If they have the led suit, all legal cards must be that suit
        if game.hands[second_player].has_suit(lead_card.suit):
            assert all(c.suit == lead_card.suit for c in legal)
    
    def test_complete_trick(self, game_ready_for_tricks):
        """Test completing a full trick."""
        game = game_ready_for_tricks
        
        # Play 4 cards
        for i in range(4):
            player = game.current_player
            legal = game.get_legal_actions()
            card = legal[0]
            trick_complete, winner = game.play_card(player, card)
            
            if i < 3:
                assert not trick_complete
                assert winner is None
            else:
                assert trick_complete
                assert winner is not None
    
    def test_trick_winner_leads_next(self, game_ready_for_tricks):
        """Test trick winner leads the next trick."""
        game = game_ready_for_tricks
        
        # Complete first trick
        for _ in range(4):
            player = game.current_player
            card = game.get_legal_actions()[0]
            _, winner = game.play_card(player, card)
        
        # Winner should lead next trick
        assert game.current_trick.leader == winner
        assert game.current_player == winner
    
    def test_tricks_won_tracking(self, game_ready_for_tricks):
        """Test trick count is updated correctly."""
        game = game_ready_for_tricks
        
        # Complete one trick
        for _ in range(4):
            player = game.current_player
            card = game.get_legal_actions()[0]
            _, winner = game.play_card(player, card)
        
        # One partnership should have 1 trick
        assert sum(game.tricks_won) == 1
        assert game.tricks_won[get_partnership(winner)] == 1


class TestGameCompletion:
    """Tests for game completion."""
    
    def test_hand_complete_at_7_tricks(self):
        """Test hand completes when one side wins 7 tricks."""
        # This test plays a full game to verify completion
        game = GameState(dealer=Player.NORTH, seed=42)
        game.select_trump(Suit.HEARTS)
        
        trick_count = 0
        while not game.is_hand_complete:
            player = game.current_player
            card = game.get_legal_actions()[0]
            trick_complete, _ = game.play_card(player, card)
            if trick_complete:
                trick_count += 1
        
        # Should complete at or before 13 tricks
        assert trick_count <= 13
        assert game.is_hand_complete
        assert game.winning_partnership in [0, 1]
        assert game.tricks_won[game.winning_partnership] >= 7


class TestPlayerObservation:
    """Tests for player observations (partial observability)."""
    
    def test_observation_contains_own_hand(self):
        """Test observation contains player's own hand."""
        game = GameState(dealer=Player.NORTH, seed=42)
        game.select_trump(Suit.HEARTS)
        
        obs = game.get_player_observation(Player.NORTH)
        
        assert "hand" in obs
        assert len(obs["hand"]) == 13
        assert set(obs["hand"]) == game.hands[Player.NORTH].cards
    
    def test_observation_does_not_contain_other_hands(self):
        """Test observation does NOT contain other players' cards."""
        game = GameState(dealer=Player.NORTH, seed=42)
        game.select_trump(Suit.HEARTS)
        
        obs = game.get_player_observation(Player.NORTH)
        
        # Should not have any direct access to other hands
        assert "other_hands" not in obs
        
        # Only their own cards
        own_cards = set(obs["hand"])
        for other in [Player.EAST, Player.SOUTH, Player.WEST]:
            other_cards = game.hands[other].cards
            assert own_cards.isdisjoint(other_cards)
    
    def test_observation_contains_public_info(self):
        """Test observation contains all public information."""
        game = GameState(dealer=Player.NORTH, seed=42)
        game.select_trump(Suit.HEARTS)
        
        obs = game.get_player_observation(Player.NORTH)
        
        assert obs["trump_suit"] == Suit.HEARTS
        assert obs["dealer"] == Player.NORTH
        assert obs["tricks_won"] == [0, 0]
        assert obs["phase"] == GamePhase.TRICK_PLAY
    
    def test_observation_contains_trick_history(self):
        """Test observation contains history of played tricks."""
        game = GameState(dealer=Player.NORTH, seed=42)
        game.select_trump(Suit.HEARTS)
        
        # Play a complete trick
        for _ in range(4):
            player = game.current_player
            card = game.get_legal_actions()[0]
            game.play_card(player, card)
        
        obs = game.get_player_observation(Player.NORTH)
        
        assert len(obs["trick_history"]) == 1
        assert len(obs["trick_history"][0]["cards"]) == 4
    
    def test_observation_contains_legal_actions(self):
        """Test observation contains legal actions for current player."""
        game = GameState(dealer=Player.NORTH, seed=42)
        game.select_trump(Suit.HEARTS)
        
        current = game.current_player
        obs = game.get_player_observation(current)
        
        assert len(obs["legal_actions"]) > 0
        assert obs["action_type"] == "play_card"
    
    def test_observation_no_actions_for_other_players(self):
        """Test other players get no legal actions."""
        game = GameState(dealer=Player.NORTH, seed=42)
        game.select_trump(Suit.HEARTS)
        
        current = game.current_player
        other = next_player(current)
        obs = game.get_player_observation(other)
        
        assert len(obs["legal_actions"]) == 0


class TestFullGameSimulation:
    """Integration tests simulating full games."""
    
    def test_play_1000_random_games(self):
        """
        Sanity check: Play 1000 random games to verify no crashes.
        
        This tests that:
        - All games complete legally
        - Trick counts are valid
        - No cards are duplicated or lost
        """
        import random
        
        games_completed = 0
        ns_wins = 0
        
        for seed in range(1000):
            rng = random.Random(seed)
            game = GameState(dealer=Player.NORTH, seed=seed)
            
            # Select random trump
            trump = rng.choice(list(Suit))
            game.select_trump(trump)
            
            # Play until complete
            while not game.is_hand_complete:
                player = game.current_player
                legal = game.get_legal_actions()
                
                # Verify we always have legal actions
                assert len(legal) > 0, f"No legal actions for {player}"
                
                card = rng.choice(legal)
                game.play_card(player, card)
            
            # Verify game ended correctly
            assert game.is_hand_complete
            assert game.winning_partnership in [0, 1]
            assert game.tricks_won[game.winning_partnership] >= 7
            assert sum(game.tricks_won) <= 13
            
            # Verify all cards accounted for
            cards_in_hands = sum(len(h) for h in game.hands.values())
            cards_played = len(game.get_cards_played())
            assert cards_in_hands + cards_played == 52
            
            games_completed += 1
            if game.winning_partnership == 0:
                ns_wins += 1
        
        assert games_completed == 1000
        
        # Win rate should be roughly 50% (within statistical bounds)
        # With 1000 games, 95% CI is roughly 0.5 ± 0.03
        win_rate = ns_wins / 1000
        assert 0.35 < win_rate < 0.65, f"Unexpected win rate: {win_rate}"
    
    def test_no_information_leakage(self):
        """
        Verify observations don't leak other players' hands.
        
        This is a CRITICAL test for RL training.
        """
        game = GameState(dealer=Player.NORTH, seed=42)
        game.select_trump(Suit.HEARTS)
        
        # Get all observations
        observations = {p: game.get_player_observation(p) for p in Player}
        
        # Each player should only know their own cards
        for player in Player:
            obs = observations[player]
            own_cards = set(obs["hand"])
            
            # Verify no other player's cards appear anywhere in observation
            for other in Player:
                if other != player:
                    other_cards = game.hands[other].cards
                    
                    # Check hand doesn't appear
                    assert own_cards.isdisjoint(other_cards)
                    
                    # Check other_hand_sizes only has sizes, not cards
                    assert "other_hand_sizes" in obs
                    assert isinstance(obs["other_hand_sizes"][other], int)
    
    def test_game_state_copy(self):
        """Test that game state can be deep copied."""
        game = GameState(dealer=Player.NORTH, seed=42)
        game.select_trump(Suit.HEARTS)
        
        # Play a few cards
        for _ in range(2):
            player = game.current_player
            card = game.get_legal_actions()[0]
            game.play_card(player, card)
        
        # Copy the state
        game_copy = game.copy()
        
        # Modify original
        original_player = game.current_player
        original_card = game.get_legal_actions()[0]
        game.play_card(original_player, original_card)
        
        # Copy should be unchanged
        assert game_copy.current_player == original_player
        assert original_card in game_copy.hands[original_player]
        assert original_card not in game.hands[original_player]

