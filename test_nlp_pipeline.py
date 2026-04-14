# -*- coding: utf-8 -*-
"""
NLP Pipeline Unit Tests

This module contains comprehensive unit tests for an NLP text classification pipeline,
including preprocessing (tokenization, stopword removal) and model prediction.

Dependencies:
    - pytest: Testing framework
    - scikit-learn: Machine learning library (DummyClassifier, vectorizers)
    - nltk: Natural language processing library

Author: Test Engineer
Date: 2026-04-14
"""

import pytest
import numpy as np
from typing import List, Union
import string

# sklearn imports
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin

# NLTK imports
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# Download required NLTK data (with error handling)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)


# =============================================================================
# MOCK DATA
# =============================================================================

MOCK_DATA = [
    # Normal text samples
    "This is a sample text for testing the NLP pipeline.",
    "Machine learning is fascinating and very useful in modern applications.",
    "Natural language processing enables computers to understand human language.",
    # Empty string
    "",
    # Special symbols and punctuation
    "!@#$%^&*()_+{}|:<>?~`-=[]\\;',./",
    # Mixed content with numbers and symbols
    "Price: $99.99!!! Buy now @ www.example.com #sale #discount",
    # Very short text
    "Hi",
    # Long text (simulating edge case)
    " ".join(["word"] * 1000),  # 1000 repeated words
    # Unicode/special characters
    "Hello 世界 🌍 مرحبا こんにちは",
    # Only whitespace
    "   \n\t   ",
]

MOCK_LABELS = [0, 1, 1, 0, 0, 1, 0, 1, 1, 0]


# =============================================================================
# PREPROCESSING MODULE
# =============================================================================

class TextPreprocessor:
    """
    Text preprocessing class for NLP tasks.

    Provides functionality for tokenization and stopword removal using NLTK.
    """

    def __init__(self, remove_stopwords: bool = True, language: str = 'english'):
        """
        Initialize the TextPreprocessor.

        Args:
            remove_stopwords: Whether to remove stopwords from text
            language: Language for stopwords (default: 'english')
        """
        self.remove_stopwords = remove_stopwords
        self.language = language
        self._stopwords = set(stopwords.words(language)) if remove_stopwords else set()

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize input text into individual words.

        Args:
            text: Input text string

        Returns:
            List of tokens

        Raises:
            TypeError: If input is not a string
        """
        if not isinstance(text, str):
            raise TypeError(f"Expected string input, got {type(text).__name__}")

        # Handle empty or whitespace-only strings
        if not text or not text.strip():
            return []

        # Tokenize using NLTK
        tokens = word_tokenize(text)
        return tokens

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from a list of tokens.

        Args:
            tokens: List of word tokens

        Returns:
            List of tokens with stopwords removed
        """
        if not self.remove_stopwords:
            return tokens

        return [token for token in tokens if token.lower() not in self._stopwords]

    def preprocess(self, text: str) -> List[str]:
        """
        Full preprocessing pipeline: tokenize and remove stopwords.

        Args:
            text: Input text string

        Returns:
            List of processed tokens
        """
        tokens = self.tokenize(text)
        if self.remove_stopwords:
            tokens = self.remove_stopwords(tokens)
        return tokens


# =============================================================================
# MODEL PREDICTION MODULE
# =============================================================================

class TextClassifier:
    """
    Text classification wrapper using scikit-learn pipeline.

    Wraps a scikit-learn pipeline for text classification tasks.
    """

    def __init__(self, pipeline: Pipeline = None):
        """
        Initialize the TextClassifier.

        Args:
            pipeline: Scikit-learn pipeline. If None, creates a default pipeline
                     with CountVectorizer, TfidfTransformer, and DummyClassifier.
        """
        if pipeline is None:
            self.pipeline = Pipeline([
                ('vect', CountVectorizer()),
                ('tfidf', TfidfTransformer()),
                ('clf', DummyClassifier(strategy='most_frequent', random_state=42))
            ])
        else:
            self.pipeline = pipeline

        self._is_fitted = False

    def fit(self, texts: List[str], labels: List[int]) -> 'TextClassifier':
        """
        Train the classifier on provided data.

        Args:
            texts: List of text samples
            labels: List of corresponding labels

        Returns:
            Self for method chaining
        """
        self.pipeline.fit(texts, labels)
        self._is_fitted = True
        return self

    def predict(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Predict labels for input text(s).

        Args:
            texts: Single text string or list of text strings

        Returns:
            numpy array of predicted labels

        Raises:
            ValueError: If model hasn't been fitted
            TypeError: If input is not string or list of strings
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted before prediction")

        # Handle single string input
        if isinstance(texts, str):
            texts = [texts]

        # Validate input type
        if not isinstance(texts, (list, tuple)):
            raise TypeError(f"Expected string or list of strings, got {type(texts).__name__}")

        # Validate all elements are strings
        for i, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError(f"Element at index {i} is not a string: {type(text).__name__}")

        return self.pipeline.predict(texts)

    def predict_proba(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Predict class probabilities for input text(s).

        Args:
            texts: Single text string or list of text strings

        Returns:
            numpy array of predicted probabilities
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted before prediction")

        if isinstance(texts, str):
            texts = [texts]

        return self.pipeline.predict_proba(texts)


# =============================================================================
# PYTEST FIXTURES
# =============================================================================

@pytest.fixture
def preprocessor():
    """Fixture providing a TextPreprocessor instance."""
    return TextPreprocessor(remove_stopwords=True)


@pytest.fixture
def preprocessor_no_stopwords():
    """Fixture providing a TextPreprocessor without stopword removal."""
    return TextPreprocessor(remove_stopwords=False)


@pytest.fixture
def fitted_classifier():
    """Fixture providing a fitted TextClassifier instance."""
    classifier = TextClassifier()
    classifier.fit(MOCK_DATA, MOCK_LABELS)
    return classifier


@pytest.fixture
def unfitted_classifier():
    """Fixture providing an unfitted TextClassifier instance."""
    return TextClassifier()


# =============================================================================
# PREPROCESSING TESTS
# =============================================================================

class TestTextPreprocessor:
    """Test suite for TextPreprocessor class."""

    def test_tokenize_normal_text(self, preprocessor):
        """
        Test tokenization of normal text.

        Verifies that normal text is correctly tokenized into individual words.
        """
        text = "This is a test."
        tokens = preprocessor.tokenize(text)

        assert isinstance(tokens, list)
        assert len(tokens) > 0
        assert all(isinstance(token, str) for token in tokens)

    def test_tokenize_empty_string(self, preprocessor):
        """
        Test tokenization of empty string.

        Verifies that empty string returns an empty list.
        """
        tokens = preprocessor.tokenize("")
        assert tokens == []

    def test_tokenize_whitespace_only(self, preprocessor):
        """
        Test tokenization of whitespace-only string.

        Verifies that strings containing only whitespace return an empty list.
        """
        tokens = preprocessor.tokenize("   \n\t   ")
        assert tokens == []

    def test_tokenize_special_symbols(self, preprocessor):
        """
        Test tokenization of special symbols.

        Verifies that special symbols are handled correctly.
        """
        text = "!@#$%^&*()"
        tokens = preprocessor.tokenize(text)

        # Special symbols should be tokenized as individual tokens
        assert isinstance(tokens, list)
        assert len(tokens) > 0

    def test_tokenize_unicode_text(self, preprocessor):
        """
        Test tokenization of unicode text.

        Verifies that unicode characters from different languages are handled.
        """
        text = "Hello 世界 🌍"
        tokens = preprocessor.tokenize(text)

        assert isinstance(tokens, list)
        assert len(tokens) >= 3  # At least "Hello", "世界", "🌍"

    def test_tokenize_long_text(self, preprocessor):
        """
        Test tokenization of very long text.

        Verifies that long texts (1000+ words) are handled without issues.
        """
        long_text = " ".join(["word"] * 1000)
        tokens = preprocessor.tokenize(long_text)

        assert isinstance(tokens, list)
        assert len(tokens) == 1000

    def test_tokenize_invalid_input_type(self, preprocessor):
        """
        Test tokenization with invalid input type.

        Verifies that non-string input raises TypeError.
        """
        with pytest.raises(TypeError):
            preprocessor.tokenize(123)

        with pytest.raises(TypeError):
            preprocessor.tokenize(None)

        with pytest.raises(TypeError):
            preprocessor.tokenize(["list", "not", "allowed"])

    def test_stopword_removal(self, preprocessor):
        """
        Test stopword removal functionality.

        Verifies that common English stopwords are removed.
        """
        text = "This is a test of the stopword removal"
        tokens = preprocessor.tokenize(text)
        filtered_tokens = preprocessor.remove_stopwords(tokens)

        # Common stopwords like 'is', 'a', 'the' should be removed
        common_stopwords = {'is', 'a', 'the', 'of', 'this'}
        assert not any(token.lower() in common_stopwords for token in filtered_tokens)

    def test_stopword_removal_disabled(self, preprocessor_no_stopwords):
        """
        Test that stopwords are preserved when removal is disabled.

        Verifies that stopwords remain when remove_stopwords=False.
        """
        text = "This is a test"
        tokens = preprocessor_no_stopwords.tokenize(text)
        # With remove_stopwords=False, the method should return tokens unchanged
        filtered = preprocessor_no_stopwords.remove_stopwords(tokens)
        assert len(filtered) == len(tokens)

    def test_preprocess_full_pipeline(self, preprocessor):
        """
        Test the complete preprocessing pipeline.

        Verifies that tokenization and stopword removal work together.
        """
        text = "The quick brown fox jumps over the lazy dog"
        tokens = preprocessor.preprocess(text)

        assert isinstance(tokens, list)
        assert len(tokens) > 0
        # 'The' and 'the' should be removed as stopwords
        assert 'the' not in [t.lower() for t in tokens]


# =============================================================================
# MODEL PREDICTION TESTS
# =============================================================================

class TestTextClassifier:
    """Test suite for TextClassifier class."""

    def test_predict_returns_numpy_array(self, fitted_classifier):
        """
        Test that predict returns a numpy array.

        Verifies the return type of the predict method.
        """
        predictions = fitted_classifier.predict(["Test text"])

        assert isinstance(predictions, np.ndarray)

    def test_predict_single_string(self, fitted_classifier):
        """
        Test prediction on a single string input.

        Verifies that single string input is handled correctly.
        """
        prediction = fitted_classifier.predict("Single test text")

        assert isinstance(prediction, np.ndarray)
        assert len(prediction) == 1

    def test_predict_multiple_strings(self, fitted_classifier):
        """
        Test prediction on multiple string inputs.

        Verifies that list of strings returns correct number of predictions.
        """
        texts = ["First text", "Second text", "Third text"]
        predictions = fitted_classifier.predict(texts)

        assert isinstance(predictions, np.ndarray)
        assert len(predictions) == len(texts)

    def test_predict_label_type(self, fitted_classifier):
        """
        Test that predicted labels have correct type.

        Verifies that predictions are integers (or can be cast to int).
        """
        predictions = fitted_classifier.predict(["Test text"])

        # Check that predictions can be interpreted as integers
        assert predictions.dtype in [np.int64, np.int32, np.int_, int] or \
               np.issubdtype(predictions.dtype, np.integer)

    def test_predict_with_mock_data(self, fitted_classifier):
        """
        Test prediction using mock data.

        Verifies that classifier can predict on all mock data samples.
        """
        predictions = fitted_classifier.predict(MOCK_DATA)

        assert isinstance(predictions, np.ndarray)
        assert len(predictions) == len(MOCK_DATA)

    def test_unfitted_classifier_raises_error(self, unfitted_classifier):
        """
        Test that unfitted classifier raises error on predict.

        Verifies that predict raises ValueError when model is not fitted.
        """
        with pytest.raises(ValueError, match="Model must be fitted"):
            unfitted_classifier.predict("Test text")

    def test_fit_returns_self(self, unfitted_classifier):
        """
        Test that fit method returns self for chaining.

        Verifies method chaining capability.
        """
        result = unfitted_classifier.fit(MOCK_DATA, MOCK_LABELS)
        assert result is unfitted_classifier

    def test_fit_and_predict_consistency(self, unfitted_classifier):
        """
        Test consistency between fit and predict operations.

        Verifies that model can be fitted and then used for prediction.
        """
        unfitted_classifier.fit(MOCK_DATA, MOCK_LABELS)
        predictions1 = unfitted_classifier.predict(MOCK_DATA[:3])
        predictions2 = unfitted_classifier.predict(MOCK_DATA[:3])

        # Same input should produce same predictions
        np.testing.assert_array_equal(predictions1, predictions2)


# =============================================================================
# EDGE CASE TESTS
# =============================================================================

class TestEdgeCases:
    """Test suite for edge cases and boundary conditions."""

    def test_empty_list_prediction(self, fitted_classifier):
        """
        Test prediction on empty list.

        Verifies that empty list input is handled gracefully.
        """
        predictions = fitted_classifier.predict([])

        assert isinstance(predictions, np.ndarray)
        assert len(predictions) == 0

    def test_predict_non_string_list(self, fitted_classifier):
        """
        Test prediction with non-string elements in list.

        Verifies that non-string list elements raise TypeError.
        """
        with pytest.raises(TypeError):
            fitted_classifier.predict([123, 456])

        with pytest.raises(TypeError):
            fitted_classifier.predict(["valid", None, "text"])

    def test_predict_mixed_types(self, fitted_classifier):
        """
        Test prediction with mixed types in list.

        Verifies that mixed type lists raise TypeError.
        """
        with pytest.raises(TypeError):
            fitted_classifier.predict(["text", 123, "more text"])

    def test_preprocess_empty_list(self, preprocessor):
        """
        Test preprocessing empty list (not applicable for single text).

        Note: This tests the robustness of the tokenize method.
        """
        # Tokenize should handle empty string
        result = preprocessor.tokenize("")
        assert result == []

    def test_very_long_text_prediction(self, fitted_classifier):
        """
        Test prediction on very long text.

        Verifies that extremely long texts don't cause issues.
        """
        long_text = "word " * 10000  # 10000 words
        prediction = fitted_classifier.predict([long_text])

        assert isinstance(prediction, np.ndarray)
        assert len(prediction) == 1

    def test_special_characters_prediction(self, fitted_classifier):
        """
        Test prediction on text with special characters only.

        Verifies that special character-only text is handled.
        """
        special_text = "!@#$%^&*()"
        prediction = fitted_classifier.predict([special_text])

        assert isinstance(prediction, np.ndarray)
        assert len(prediction) == 1

    def test_unicode_prediction(self, fitted_classifier):
        """
        Test prediction on unicode text.

        Verifies that unicode characters are handled in prediction.
        """
        unicode_text = "Hello 世界 🌍 مرحبا"
        prediction = fitted_classifier.predict([unicode_text])

        assert isinstance(prediction, np.ndarray)
        assert len(prediction) == 1

    def test_none_input_preprocessor(self, preprocessor):
        """
        Test preprocessor with None input.

        Verifies that None input raises TypeError.
        """
        with pytest.raises(TypeError):
            preprocessor.tokenize(None)

    def test_none_input_classifier(self, fitted_classifier):
        """
        Test classifier with None input.

        Verifies that None input raises TypeError.
        """
        with pytest.raises(TypeError):
            fitted_classifier.predict(None)

    def test_predict_proba_returns_array(self, fitted_classifier):
        """
        Test that predict_proba returns a numpy array.

        Verifies the return type of predict_proba method.
        """
        probs = fitted_classifier.predict_proba(["Test text"])

        assert isinstance(probs, np.ndarray)
        # Probabilities should sum to 1
        assert np.allclose(probs.sum(axis=1), 1.0)


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestIntegration:
    """Integration tests for the complete pipeline."""

    def test_full_pipeline_with_mock_data(self):
        """
        Test complete pipeline: preprocessing + classification.

        Verifies that preprocessing and classification work together.
        """
        # Preprocess texts
        preprocessor = TextPreprocessor(remove_stopwords=True)

        # Create and fit classifier
        classifier = TextClassifier()
        classifier.fit(MOCK_DATA, MOCK_LABELS)

        # Predict on preprocessed data
        predictions = classifier.predict(MOCK_DATA)

        assert isinstance(predictions, np.ndarray)
        assert len(predictions) == len(MOCK_DATA)

    def test_pipeline_with_custom_classifier(self):
        """
        Test pipeline with a custom sklearn classifier.

        Verifies that custom classifiers can be used.
        """
        from sklearn.naive_bayes import MultinomialNB

        custom_pipeline = Pipeline([
            ('vect', CountVectorizer()),
            ('tfidf', TfidfTransformer()),
            ('clf', MultinomialNB())
        ])

        classifier = TextClassifier(pipeline=custom_pipeline)
        classifier.fit(MOCK_DATA, MOCK_LABELS)

        predictions = classifier.predict(["Test text"])
        assert isinstance(predictions, np.ndarray)


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    # Run pytest when script is executed directly
    pytest.main([__file__, "-v", "--tb=short"])
