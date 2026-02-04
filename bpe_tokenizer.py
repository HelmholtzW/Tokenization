"""
BPE Tokenizer Assignment

Implement a simple Byte Pair Encoding tokenizer from scratch.
Complete the methods marked with TODO.
"""

from collections import Counter


class SimpleBPE:
    def __init__(self):
        self.vocab = {}  # token -> id
        self.id_to_token = {}  # id -> token (for decoding)
        self.merges = []  # list of (pair, merged_token) in order learned

    def _get_word_frequencies(self, corpus: list[str]) -> dict[tuple, int]:
        """
        Convert corpus to word frequencies with characters split.

        Args:
            corpus: List of strings (sentences/documents)

        Returns:
            Dictionary mapping character tuples to their frequency

        Example:
            Input: ["the cat", "the mat"]
            Output: {('t', 'h', 'e'): 2, ('c', 'a', 't'): 1, ('m', 'a', 't'): 1}
        """
        # TODO: Implement this
        pass

    def _count_pairs(self, word_freqs: dict[tuple, int]) -> Counter:
        """
        Count frequency of adjacent pairs across all words.

        Args:
            word_freqs: Dictionary from _get_word_frequencies

        Returns:
            Counter with pair frequencies

        Example:
            Input: {('t', 'h', 'e'): 2, ('c', 'a', 't'): 1}
            Output: Counter({('t', 'h'): 2, ('h', 'e'): 2, ('c', 'a'): 1, ('a', 't'): 1})
        """
        # TODO: Implement this
        pass

    def _merge_pair(self, word_freqs: dict[tuple, int], pair: tuple) -> dict[tuple, int]:
        """
        Merge all occurrences of pair in word_freqs.

        Args:
            word_freqs: Dictionary from _get_word_frequencies
            pair: Tuple of two tokens to merge

        Returns:
            New word_freqs with pair merged

        Example:
            Input: {('t', 'h', 'e'): 2}, pair=('t', 'h')
            Output: {('th', 'e'): 2}
        """
        # TODO: Implement this
        pass

    def train(self, corpus: list[str], num_merges: int) -> None:
        """
        Train BPE on corpus for num_merges iterations.

        Should:
        1. Initialize vocab with all unique characters
        2. Repeatedly find most frequent pair and merge it
        3. Store merges in order for later tokenization
        4. Update both vocab and id_to_token

        Args:
            corpus: List of strings to train on
            num_merges: Number of merge operations to perform
        """
        # TODO: Implement this
        pass

    def tokenize(self, text: str) -> list[int]:
        """
        Tokenize text using learned vocabulary.

        Should:
        1. Split text into characters
        2. Apply learned merges in order
        3. Convert tokens to IDs

        Args:
            text: String to tokenize (single word, no spaces)

        Returns:
            List of token IDs

        Raises:
            ValueError: If text contains characters not in vocabulary
        """
        # TODO: Implement this
        pass

    def decode(self, token_ids: list[int]) -> str:
        """
        Convert token IDs back to text.

        Args:
            token_ids: List of token IDs

        Returns:
            Decoded string

        Raises:
            ValueError: If token_ids contains unknown IDs
        """
        # TODO: Implement this
        pass


# For local testing
if __name__ == "__main__":
    corpus = [
        "old older oldest",
        "new newer newest"
    ]

    bpe = SimpleBPE()
    bpe.train(corpus, num_merges=7)

    print("Vocabulary:", bpe.vocab)
    print("Merges:", bpe.merges)
    print()

    # Test tokenization
    test_words = ["old", "older", "oldest", "new", "newer", "newest", "nest"]
    for word in test_words:
        try:
            tokens = bpe.tokenize(word)
            decoded = bpe.decode(tokens)
            print(f"'{word}' -> {tokens} -> '{decoded}'")
        except ValueError as e:
            print(f"'{word}' -> Error: {e}")
