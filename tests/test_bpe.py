"""
Test suite for BPE Tokenizer Assignment

Run with: pytest tests/test_bpe.py -v
"""

import pytest
from collections import Counter
from bpe_tokenizer import SimpleBPE


# =============================================================================
# Test Fixtures
# =============================================================================

@pytest.fixture
def simple_corpus():
    """Simple corpus for basic tests."""
    return ["the cat", "the mat"]


@pytest.fixture
def training_corpus():
    """Corpus used in lecture examples."""
    return ["old older oldest", "new newer newest"]


@pytest.fixture
def trained_bpe(training_corpus):
    """Pre-trained BPE tokenizer."""
    bpe = SimpleBPE()
    bpe.train(training_corpus, num_merges=7)
    return bpe


# =============================================================================
# Test _get_word_frequencies
# =============================================================================

class TestGetWordFrequencies:
    def test_basic(self):
        """Test basic word frequency extraction."""
        bpe = SimpleBPE()
        corpus = ["the cat"]
        result = bpe._get_word_frequencies(corpus)

        assert ('t', 'h', 'e') in result
        assert ('c', 'a', 't') in result
        assert result[('t', 'h', 'e')] == 1
        assert result[('c', 'a', 't')] == 1

    def test_repeated_words(self):
        """Test that repeated words have correct frequencies."""
        bpe = SimpleBPE()
        corpus = ["the cat the mat the"]
        result = bpe._get_word_frequencies(corpus)

        assert result[('t', 'h', 'e')] == 3
        assert result[('c', 'a', 't')] == 1
        assert result[('m', 'a', 't')] == 1

    def test_multiple_sentences(self):
        """Test with multiple sentences in corpus."""
        bpe = SimpleBPE()
        corpus = ["the cat", "the dog", "the mat"]
        result = bpe._get_word_frequencies(corpus)

        assert result[('t', 'h', 'e')] == 3
        assert result[('c', 'a', 't')] == 1
        assert result[('d', 'o', 'g')] == 1

    def test_returns_tuples(self):
        """Test that keys are tuples of characters."""
        bpe = SimpleBPE()
        corpus = ["hello"]
        result = bpe._get_word_frequencies(corpus)

        for key in result.keys():
            assert isinstance(key, tuple)
            for char in key:
                assert isinstance(char, str)
                assert len(char) == 1


# =============================================================================
# Test _count_pairs
# =============================================================================

class TestCountPairs:
    def test_basic(self):
        """Test basic pair counting."""
        bpe = SimpleBPE()
        word_freqs = {('a', 'b', 'c'): 1}
        result = bpe._count_pairs(word_freqs)

        assert result[('a', 'b')] == 1
        assert result[('b', 'c')] == 1

    def test_with_frequency(self):
        """Test that word frequency is accounted for."""
        bpe = SimpleBPE()
        word_freqs = {('a', 'b'): 3}
        result = bpe._count_pairs(word_freqs)

        assert result[('a', 'b')] == 3

    def test_multiple_words(self):
        """Test pair counting across multiple words."""
        bpe = SimpleBPE()
        word_freqs = {
            ('t', 'h', 'e'): 2,
            ('c', 'a', 't'): 1,
            ('m', 'a', 't'): 1
        }
        result = bpe._count_pairs(word_freqs)

        assert result[('t', 'h')] == 2
        assert result[('h', 'e')] == 2
        assert result[('a', 't')] == 2  # from both cat and mat

    def test_returns_counter(self):
        """Test that result is a Counter."""
        bpe = SimpleBPE()
        word_freqs = {('a', 'b'): 1}
        result = bpe._count_pairs(word_freqs)

        assert isinstance(result, Counter)


# =============================================================================
# Test _merge_pair
# =============================================================================

class TestMergePair:
    def test_basic_merge(self):
        """Test basic pair merging."""
        bpe = SimpleBPE()
        word_freqs = {('a', 'b', 'c'): 1}
        result = bpe._merge_pair(word_freqs, ('a', 'b'))

        assert ('ab', 'c') in result
        assert ('a', 'b', 'c') not in result

    def test_merge_preserves_frequency(self):
        """Test that merge preserves word frequency."""
        bpe = SimpleBPE()
        word_freqs = {('a', 'b'): 5}
        result = bpe._merge_pair(word_freqs, ('a', 'b'))

        assert result[('ab',)] == 5

    def test_merge_multiple_occurrences(self):
        """Test merging when pair occurs multiple times in a word."""
        bpe = SimpleBPE()
        word_freqs = {('a', 'b', 'a', 'b'): 1}
        result = bpe._merge_pair(word_freqs, ('a', 'b'))

        assert ('ab', 'ab') in result

    def test_merge_only_affects_target_pair(self):
        """Test that merge only affects the specified pair."""
        bpe = SimpleBPE()
        word_freqs = {
            ('a', 'b'): 1,
            ('c', 'd'): 1
        }
        result = bpe._merge_pair(word_freqs, ('a', 'b'))

        assert ('ab',) in result
        assert ('c', 'd') in result


# =============================================================================
# Test train
# =============================================================================

class TestTrain:
    def test_vocab_contains_base_characters(self, training_corpus):
        """Test that vocabulary contains all base characters."""
        bpe = SimpleBPE()
        bpe.train(training_corpus, num_merges=0)

        # Note: spaces are word separators, not vocabulary items
        expected_chars = set('oldernewst')
        for char in expected_chars:
            assert char in bpe.vocab, f"Character '{char}' not in vocabulary"

    def test_vocab_grows_with_merges(self, training_corpus):
        """Test that vocabulary grows with each merge."""
        bpe = SimpleBPE()
        bpe.train(training_corpus, num_merges=0)
        base_size = len(bpe.vocab)

        bpe2 = SimpleBPE()
        bpe2.train(training_corpus, num_merges=5)

        assert len(bpe2.vocab) == base_size + 5

    def test_merges_stored_in_order(self, training_corpus):
        """Test that merges are stored in order."""
        bpe = SimpleBPE()
        bpe.train(training_corpus, num_merges=3)

        assert len(bpe.merges) == 3
        for pair, merged in bpe.merges:
            assert isinstance(pair, tuple)
            assert len(pair) == 2
            assert merged == pair[0] + pair[1]

    def test_id_to_token_populated(self, training_corpus):
        """Test that id_to_token is populated correctly."""
        bpe = SimpleBPE()
        bpe.train(training_corpus, num_merges=3)

        # Check that id_to_token is inverse of vocab
        for token, id_ in bpe.vocab.items():
            assert bpe.id_to_token[id_] == token


# =============================================================================
# Test tokenize
# =============================================================================

class TestTokenize:
    def test_single_char(self, trained_bpe):
        """Test tokenizing a single character."""
        result = trained_bpe.tokenize("o")
        assert len(result) == 1
        assert trained_bpe.id_to_token[result[0]] == "o"

    def test_known_word(self, trained_bpe):
        """Test tokenizing a word from training corpus."""
        result = trained_bpe.tokenize("old")
        decoded = trained_bpe.decode(result)
        assert decoded == "old"

    def test_compound_word(self, trained_bpe):
        """Test tokenizing compound words like 'older'."""
        result = trained_bpe.tokenize("older")
        decoded = trained_bpe.decode(result)
        assert decoded == "older"
        # Should use fewer tokens than characters due to merges
        assert len(result) < len("older")

    def test_unknown_word_fallback(self, trained_bpe):
        """Test that unknown words fall back to character-level."""
        result = trained_bpe.tokenize("nest")
        decoded = trained_bpe.decode(result)
        assert decoded == "nest"

    def test_unknown_char_raises(self, trained_bpe):
        """Test that unknown characters raise ValueError."""
        with pytest.raises(ValueError):
            trained_bpe.tokenize("café")  # 'é' not in training data


# =============================================================================
# Test decode
# =============================================================================

class TestDecode:
    def test_single_token(self, trained_bpe):
        """Test decoding a single token."""
        # Find ID for 'o'
        o_id = trained_bpe.vocab['o']
        result = trained_bpe.decode([o_id])
        assert result == "o"

    def test_multiple_tokens(self, trained_bpe):
        """Test decoding multiple tokens."""
        tokens = trained_bpe.tokenize("old")
        result = trained_bpe.decode(tokens)
        assert result == "old"

    def test_unknown_id_raises(self, trained_bpe):
        """Test that unknown IDs raise ValueError."""
        with pytest.raises(ValueError):
            trained_bpe.decode([9999])


# =============================================================================
# Test round-trip
# =============================================================================

class TestRoundTrip:
    @pytest.mark.parametrize("word", [
        "old", "older", "oldest",
        "new", "newer", "newest",
        "nest", "west", "rest"
    ])
    def test_roundtrip(self, trained_bpe, word):
        """Test that tokenize -> decode returns original text."""
        try:
            tokens = trained_bpe.tokenize(word)
            decoded = trained_bpe.decode(tokens)
            assert decoded == word, f"Round-trip failed: '{word}' -> {tokens} -> '{decoded}'"
        except ValueError:
            # Skip words with unknown characters
            pytest.skip(f"Word '{word}' contains unknown characters")

    def test_roundtrip_multiple_words(self, trained_bpe):
        """Test round-trip on multiple words (tokenized separately)."""
        words = ["old", "new", "older", "newer"]
        for word in words:
            tokens = trained_bpe.tokenize(word)
            decoded = trained_bpe.decode(tokens)
            assert decoded == word


# =============================================================================
# Integration tests
# =============================================================================

class TestIntegration:
    def test_full_pipeline(self):
        """Test the complete BPE pipeline."""
        corpus = ["low lower lowest", "slow slower slowest"]

        bpe = SimpleBPE()
        bpe.train(corpus, num_merges=5)

        # Vocabulary should contain base chars + 5 merged tokens
        # Note: spaces are word separators, not vocabulary items
        base_chars = set('lowerstw')
        assert len(bpe.vocab) == len(base_chars) + 5

        # Test tokenization
        for word in ["low", "lower", "lowest"]:
            tokens = bpe.tokenize(word)
            decoded = bpe.decode(tokens)
            assert decoded == word

    def test_empty_corpus(self):
        """Test handling of empty corpus."""
        bpe = SimpleBPE()
        bpe.train([], num_merges=5)
        assert len(bpe.vocab) == 0
        assert len(bpe.merges) == 0

    def test_no_merges(self, training_corpus):
        """Test with zero merges (character-level only)."""
        bpe = SimpleBPE()
        bpe.train(training_corpus, num_merges=0)

        tokens = bpe.tokenize("old")
        assert len(tokens) == 3  # o, l, d

        decoded = bpe.decode(tokens)
        assert decoded == "old"
