"""
Comprehensive tests for card utilities.

Run with: pytest tests/test_cards.py -v
"""

import pytest
from courtpiece_rl.utils.cards import (
    Suit, Rank, Card, Deck,
    cards_to_indices, indices_to_cards,
    one_hot_encode_cards, one_hot_encode_suit,
    SUIT_SYMBOLS, RANK_SYMBOLS,
)


class TestSuit:
    """Tests for Suit enum."""
    
    def test_suit_values(self):
        """Verify suit integer values."""
        assert Suit.SPADES == 0
        assert Suit.HEARTS == 1
        assert Suit.DIAMONDS == 2
        assert Suit.CLUBS == 3
    
    def test_suit_count(self):
        """Verify we have exactly 4 suits."""
        assert len(Suit) == 4
    
    def test_suit_symbols(self):
        """Verify all suits have symbols."""
        for suit in Suit:
            assert suit in SUIT_SYMBOLS
            assert len(SUIT_SYMBOLS[suit]) == 1


class TestRank:
    """Tests for Rank enum."""
    
    def test_rank_values(self):
        """Verify rank integer values (2=0, A=12)."""
        assert Rank.TWO == 0
        assert Rank.THREE == 1
        assert Rank.TEN == 8
        assert Rank.JACK == 9
        assert Rank.QUEEN == 10
        assert Rank.KING == 11
        assert Rank.ACE == 12
    
    def test_rank_count(self):
        """Verify we have exactly 13 ranks."""
        assert len(Rank) == 13
    
    def test_rank_ordering(self):
        """Verify ranks are ordered correctly for comparison."""
        assert Rank.TWO < Rank.THREE < Rank.TEN < Rank.JACK
        assert Rank.JACK < Rank.QUEEN < Rank.KING < Rank.ACE
    
    def test_rank_symbols(self):
        """Verify all ranks have symbols."""
        for rank in Rank:
            assert rank in RANK_SYMBOLS


class TestCard:
    """Tests for Card class."""
    
    def test_card_creation(self):
        """Test basic card creation."""
        card = Card(Suit.SPADES, Rank.ACE)
        assert card.suit == Suit.SPADES
        assert card.rank == Rank.ACE
    
    def test_card_immutable(self):
        """Verify cards are immutable (frozen dataclass)."""
        card = Card(Suit.SPADES, Rank.ACE)
        with pytest.raises(AttributeError):
            card.suit = Suit.HEARTS
    
    def test_card_hashable(self):
        """Verify cards can be used in sets and dicts."""
        card1 = Card(Suit.SPADES, Rank.ACE)
        card2 = Card(Suit.SPADES, Rank.ACE)
        card3 = Card(Suit.HEARTS, Rank.ACE)
        
        # Same cards should be equal and have same hash
        assert card1 == card2
        assert hash(card1) == hash(card2)
        
        # Different cards should not be equal
        assert card1 != card3
        
        # Can use in set
        card_set = {card1, card2, card3}
        assert len(card_set) == 2  # card1 and card2 are same
    
    def test_card_index(self):
        """Test card index calculation."""
        # First card of each suit
        assert Card(Suit.SPADES, Rank.TWO).index == 0
        assert Card(Suit.HEARTS, Rank.TWO).index == 13
        assert Card(Suit.DIAMONDS, Rank.TWO).index == 26
        assert Card(Suit.CLUBS, Rank.TWO).index == 39
        
        # Last card of each suit
        assert Card(Suit.SPADES, Rank.ACE).index == 12
        assert Card(Suit.HEARTS, Rank.ACE).index == 25
        assert Card(Suit.DIAMONDS, Rank.ACE).index == 38
        assert Card(Suit.CLUBS, Rank.ACE).index == 51
    
    def test_card_from_index(self):
        """Test creating card from index."""
        for i in range(52):
            card = Card.from_index(i)
            assert card.index == i
    
    def test_card_from_index_invalid(self):
        """Test invalid indices raise errors."""
        with pytest.raises(ValueError):
            Card.from_index(-1)
        with pytest.raises(ValueError):
            Card.from_index(52)
        with pytest.raises(ValueError):
            Card.from_index(100)
    
    def test_card_from_string(self):
        """Test parsing cards from strings."""
        # Symbol format
        assert Card.from_string("A♠") == Card(Suit.SPADES, Rank.ACE)
        assert Card.from_string("10♥") == Card(Suit.HEARTS, Rank.TEN)
        assert Card.from_string("2♦") == Card(Suit.DIAMONDS, Rank.TWO)
        assert Card.from_string("K♣") == Card(Suit.CLUBS, Rank.KING)
        
        # Letter format
        assert Card.from_string("AS") == Card(Suit.SPADES, Rank.ACE)
        assert Card.from_string("10H") == Card(Suit.HEARTS, Rank.TEN)
        assert Card.from_string("2D") == Card(Suit.DIAMONDS, Rank.TWO)
        assert Card.from_string("KC") == Card(Suit.CLUBS, Rank.KING)
        
        # Lowercase
        assert Card.from_string("as") == Card(Suit.SPADES, Rank.ACE)
        assert Card.from_string("10h") == Card(Suit.HEARTS, Rank.TEN)
    
    def test_card_from_string_invalid(self):
        """Test invalid strings raise errors."""
        with pytest.raises(ValueError):
            Card.from_string("X♠")  # Invalid rank
        with pytest.raises(ValueError):
            Card.from_string("AX")  # Invalid suit
        with pytest.raises(ValueError):
            Card.from_string("")  # Empty string
    
    def test_card_str(self):
        """Test string representation."""
        assert str(Card(Suit.SPADES, Rank.ACE)) == "A♠"
        assert str(Card(Suit.HEARTS, Rank.TEN)) == "10♥"
        assert str(Card(Suit.DIAMONDS, Rank.TWO)) == "2♦"
        assert str(Card(Suit.CLUBS, Rank.KING)) == "K♣"
    
    def test_card_repr(self):
        """Test debug representation."""
        card = Card(Suit.SPADES, Rank.ACE)
        assert "SPADES" in repr(card)
        assert "ACE" in repr(card)


class TestCardBeats:
    """Tests for card comparison logic."""
    
    def test_higher_rank_beats_lower_same_suit(self):
        """Higher rank wins when same suit."""
        ace_spades = Card(Suit.SPADES, Rank.ACE)
        king_spades = Card(Suit.SPADES, Rank.KING)
        two_spades = Card(Suit.SPADES, Rank.TWO)
        
        assert ace_spades.beats(king_spades, led_suit=Suit.SPADES)
        assert king_spades.beats(two_spades, led_suit=Suit.SPADES)
        assert ace_spades.beats(two_spades, led_suit=Suit.SPADES)
        
        assert not king_spades.beats(ace_spades, led_suit=Suit.SPADES)
        assert not two_spades.beats(king_spades, led_suit=Suit.SPADES)
    
    def test_trump_beats_non_trump(self):
        """Trump always beats non-trump."""
        two_hearts = Card(Suit.HEARTS, Rank.TWO)  # Low trump
        ace_spades = Card(Suit.SPADES, Rank.ACE)  # High non-trump
        
        # Hearts is trump, spades is led
        assert two_hearts.beats(ace_spades, led_suit=Suit.SPADES, trump_suit=Suit.HEARTS)
        assert not ace_spades.beats(two_hearts, led_suit=Suit.SPADES, trump_suit=Suit.HEARTS)
    
    def test_higher_trump_beats_lower_trump(self):
        """Higher trump beats lower trump."""
        ace_hearts = Card(Suit.HEARTS, Rank.ACE)
        two_hearts = Card(Suit.HEARTS, Rank.TWO)
        
        # Hearts is trump
        assert ace_hearts.beats(two_hearts, led_suit=Suit.SPADES, trump_suit=Suit.HEARTS)
        assert not two_hearts.beats(ace_hearts, led_suit=Suit.SPADES, trump_suit=Suit.HEARTS)
    
    def test_led_suit_beats_non_led(self):
        """Card of led suit beats card of different non-trump suit."""
        two_spades = Card(Suit.SPADES, Rank.TWO)  # Low, but follows suit
        ace_diamonds = Card(Suit.DIAMONDS, Rank.ACE)  # High, but doesn't follow
        
        # Spades led, no trump
        assert two_spades.beats(ace_diamonds, led_suit=Suit.SPADES)
        assert not ace_diamonds.beats(two_spades, led_suit=Suit.SPADES)
    
    def test_neither_follows_neither_trump(self):
        """When neither follows suit and no trump, first card wins (beats returns False)."""
        ace_diamonds = Card(Suit.DIAMONDS, Rank.ACE)
        king_clubs = Card(Suit.CLUBS, Rank.KING)
        
        # Spades led, hearts trump - neither card follows or is trump
        # First played should win, so second doesn't beat first
        assert not ace_diamonds.beats(king_clubs, led_suit=Suit.SPADES, trump_suit=Suit.HEARTS)
        assert not king_clubs.beats(ace_diamonds, led_suit=Suit.SPADES, trump_suit=Suit.HEARTS)
    
    def test_no_trump_game(self):
        """Test game without trump suit."""
        ace_spades = Card(Suit.SPADES, Rank.ACE)
        king_spades = Card(Suit.SPADES, Rank.KING)
        ace_hearts = Card(Suit.HEARTS, Rank.ACE)
        
        # Spades led, no trump
        assert ace_spades.beats(king_spades, led_suit=Suit.SPADES, trump_suit=None)
        assert ace_spades.beats(ace_hearts, led_suit=Suit.SPADES, trump_suit=None)


class TestDeck:
    """Tests for Deck class."""
    
    def test_deck_has_52_cards(self):
        """Verify deck has exactly 52 cards."""
        deck = Deck()
        assert len(deck) == 52
        assert deck.remaining == 52
    
    def test_deck_all_unique_cards(self):
        """Verify deck has all 52 unique cards."""
        deck = Deck(seed=42)
        all_cards = deck.deal(52)
        
        # Check uniqueness
        assert len(set(all_cards)) == 52
        
        # Check we have all indices
        indices = sorted([c.index for c in all_cards])
        assert indices == list(range(52))
    
    def test_deck_reproducible_with_seed(self):
        """Verify same seed produces same shuffle."""
        deck1 = Deck(seed=42)
        deck2 = Deck(seed=42)
        
        cards1 = deck1.deal(52)
        cards2 = deck2.deal(52)
        
        assert cards1 == cards2
    
    def test_deck_different_without_seed(self):
        """Different seeds should (almost certainly) produce different shuffles."""
        deck1 = Deck(seed=42)
        deck2 = Deck(seed=43)
        
        cards1 = deck1.deal(52)
        cards2 = deck2.deal(52)
        
        assert cards1 != cards2
    
    def test_deck_deal(self):
        """Test dealing cards."""
        deck = Deck(seed=42)
        
        hand1 = deck.deal(5)
        assert len(hand1) == 5
        assert deck.remaining == 47
        
        hand2 = deck.deal(4)
        assert len(hand2) == 4
        assert deck.remaining == 43
        
        # Hands should not overlap
        assert len(set(hand1) & set(hand2)) == 0
    
    def test_deck_deal_too_many(self):
        """Test dealing more cards than available raises error."""
        deck = Deck(seed=42)
        deck.deal(50)
        
        with pytest.raises(ValueError):
            deck.deal(5)  # Only 2 remain
    
    def test_deck_reset(self):
        """Test deck reset."""
        deck = Deck(seed=42)
        first_cards = deck.deal(5)
        deck.reset()
        
        assert deck.remaining == 52
        second_cards = deck.deal(5)
        
        # Same seed, so same first 5 cards after reset
        assert first_cards == second_cards
    
    def test_deck_court_piece_deal(self):
        """Test Court Piece dealing pattern (5-4-4)."""
        deck = Deck(seed=42)
        first_five, second_four, third_four = deck.deal_court_piece()
        
        # Verify structure
        assert len(first_five) == 4
        assert len(second_four) == 4
        assert len(third_four) == 4
        
        # Verify card counts
        for i in range(4):
            assert len(first_five[i]) == 5
            assert len(second_four[i]) == 4
            assert len(third_four[i]) == 4
        
        # Verify all cards are unique
        all_cards = []
        for i in range(4):
            all_cards.extend(first_five[i])
            all_cards.extend(second_four[i])
            all_cards.extend(third_four[i])
        
        assert len(all_cards) == 52
        assert len(set(all_cards)) == 52
        
        # Verify deck is exhausted
        assert deck.remaining == 0


class TestEncodingFunctions:
    """Tests for encoding utility functions."""
    
    def test_cards_to_indices(self):
        """Test converting cards to indices."""
        cards = [
            Card(Suit.SPADES, Rank.ACE),
            Card(Suit.HEARTS, Rank.TWO),
            Card(Suit.CLUBS, Rank.KING),
        ]
        indices = cards_to_indices(cards)
        assert indices == [12, 13, 50]
    
    def test_indices_to_cards(self):
        """Test converting indices to cards."""
        indices = [0, 25, 51]
        cards = indices_to_cards(indices)
        
        assert cards[0] == Card(Suit.SPADES, Rank.TWO)
        assert cards[1] == Card(Suit.HEARTS, Rank.ACE)
        assert cards[2] == Card(Suit.CLUBS, Rank.ACE)
    
    def test_roundtrip_conversion(self):
        """Test cards -> indices -> cards roundtrip."""
        original = [Card.from_index(i) for i in [0, 15, 30, 45]]
        indices = cards_to_indices(original)
        recovered = indices_to_cards(indices)
        assert original == recovered
    
    def test_one_hot_encode_cards(self):
        """Test one-hot encoding of cards."""
        cards = [
            Card(Suit.SPADES, Rank.TWO),   # index 0
            Card(Suit.HEARTS, Rank.ACE),   # index 25
            Card(Suit.CLUBS, Rank.ACE),    # index 51
        ]
        encoding = one_hot_encode_cards(cards)
        
        assert len(encoding) == 52
        assert sum(encoding) == 3
        assert encoding[0] == 1
        assert encoding[25] == 1
        assert encoding[51] == 1
        assert encoding[1] == 0
    
    def test_one_hot_encode_empty(self):
        """Test one-hot encoding of empty hand."""
        encoding = one_hot_encode_cards([])
        assert len(encoding) == 52
        assert sum(encoding) == 0
    
    def test_one_hot_encode_suit(self):
        """Test one-hot encoding of suit."""
        assert one_hot_encode_suit(Suit.SPADES) == [1, 0, 0, 0]
        assert one_hot_encode_suit(Suit.HEARTS) == [0, 1, 0, 0]
        assert one_hot_encode_suit(Suit.DIAMONDS) == [0, 0, 1, 0]
        assert one_hot_encode_suit(Suit.CLUBS) == [0, 0, 0, 1]
        assert one_hot_encode_suit(None) == [0, 0, 0, 0]


class TestEdgeCases:
    """Additional edge case tests."""
    
    def test_all_52_cards_exist(self):
        """Verify we can create all 52 cards."""
        cards = []
        for suit in Suit:
            for rank in Rank:
                card = Card(suit, rank)
                cards.append(card)
        
        assert len(cards) == 52
        assert len(set(cards)) == 52
    
    def test_card_comparison_symmetry(self):
        """If A beats B, then B should not beat A."""
        deck = Deck(seed=42)
        cards = deck.deal(52)
        
        # Test many random pairs
        import random
        rng = random.Random(42)
        
        for _ in range(100):
            card1, card2 = rng.sample(cards, 2)
            led_suit = rng.choice(list(Suit))
            trump_suit = rng.choice([None] + list(Suit))
            
            beats1 = card1.beats(card2, led_suit, trump_suit)
            beats2 = card2.beats(card1, led_suit, trump_suit)
            
            # At most one can beat the other (could be neither)
            assert not (beats1 and beats2), f"{card1} and {card2} both beat each other?"

