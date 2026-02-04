# BPE Tokenizer Assignment

Implement a Byte Pair Encoding (BPE) tokenizer from scratch.

## Student Workflow

### 1. Fork the Repository
- Go to https://github.com/HelmholtzW/Tokenization
- Click "Fork" (top right)
- This creates your own copy at `github.com/YOUR-USERNAME/Tokenization`

### 2. Clone Your Fork
```bash
git clone git@github.com:YOUR-USERNAME/Tokenization.git
cd Tokenization
```

### 3. Set Up Your Environment
```bash
# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 4. Implement the Solution
Complete the methods in `bpe_tokenizer.py` (see "Your Task" below).

### 5. Test Locally
```bash
# Run all tests
pytest -v

# Run a specific test class
pytest tests/test_bpe.py::TestGetWordFrequencies -v
```

### 6. Push Your Solution
```bash
git add bpe_tokenizer.py
git commit -m "Implement BPE tokenizer"
git push origin main
```

### 7. Create a Pull Request
- Go to your fork on GitHub
- Click "Contribute" → "Open Pull Request"
- Create the PR against `HelmholtzW/Tokenization`
- **GitHub Actions will automatically run the tests**
- You'll see ✅ or ❌ for each test category

### 8. Check Your Results
- Go to the "Actions" tab in your PR
- Click on the workflow run to see detailed test output
- Fix any failing tests, push again, and the tests will re-run automatically

---

## Your Task

Complete the implementation in `bpe_tokenizer.py`. You need to implement the following methods:

1. **`_get_word_frequencies(corpus)`** - Convert corpus to word frequencies with characters split
2. **`_count_pairs(word_freqs)`** - Count frequency of adjacent token pairs
3. **`_merge_pair(word_freqs, pair)`** - Merge all occurrences of a pair
4. **`train(corpus, num_merges)`** - Train BPE on corpus
5. **`tokenize(text)`** - Tokenize text using learned vocabulary
6. **`decode(token_ids)`** - Convert token IDs back to text

## Running Tests Locally

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run a specific test class
pytest tests/test_bpe.py::TestCountPairs -v
```

## Test Cases

The automated tests check:

- ✅ Word frequency extraction
- ✅ Pair counting
- ✅ Pair merging
- ✅ Full training on sample corpus
- ✅ Tokenization of known words
- ✅ Tokenization of unknown words (fallback to characters)
- ✅ Decoding back to text
- ✅ Round-trip (tokenize → decode = original)

## Hints

- Start with the helper methods (`_get_word_frequencies`, `_count_pairs`, `_merge_pair`) before tackling `train`
- The `train` method should call the helper methods
- Remember: vocabulary grows with each merge (base characters + merged tokens)
- For `tokenize`: apply merges in the same order they were learned
- Use `Counter.most_common(1)` to find the most frequent pair

## Resources

- [Original BPE Paper](https://arxiv.org/abs/1508.07909)
- [Hugging Face Tokenizers Tutorial](https://huggingface.co/docs/tokenizers/)
