import pytest
import numpy as np
from text_processing import TextPreprocessor, TextClassifier


MOCK_DATA = [
    "This is a normal sentence about machine learning and artificial intelligence.",
    "Python programming is fun for data scientists!",
    "",
    "!!!@@@###$$$%%%",
    "Natural language processing with NLTK and scikit-learn is amazing!",
    "   ",
    "A very long text " * 50,
    "Deep learning neural networks for text classification tasks.",
    "1234567890",
    "Hello! How are you doing today? I'm working on NLP projects.",
    "这是一段中文文本，用于测试多语言支持。",
    "机器学习和自然语言处理真有趣！",
    "مرحبا بكم في عالم التعلم الآلي",
    "😊😂🤖👍🎉🔥💻📊",
    "Hello 世界! 🌍 This is mixed English and 中文 with emoji 🚀",
    "🇨🇳🇺🇸🏆⭐💯✨",
]

MOCK_LABELS = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]


class TestTextPreprocessor:
    def setup_method(self):
        self.preprocessor = TextPreprocessor()

    def test_tokenize_normal_text(self):
        tokens = self.preprocessor.tokenize(MOCK_DATA[0])
        assert isinstance(tokens, list)
        assert len(tokens) > 0
        assert all(isinstance(token, str) for token in tokens)

    def test_tokenize_empty_string(self):
        tokens = self.preprocessor.tokenize(MOCK_DATA[2])
        assert isinstance(tokens, list)
        assert len(tokens) == 0

    def test_tokenize_whitespace_string(self):
        tokens = self.preprocessor.tokenize(MOCK_DATA[5])
        assert isinstance(tokens, list)
        assert len(tokens) == 0

    def test_tokenize_special_symbols(self):
        tokens = self.preprocessor.tokenize(MOCK_DATA[3])
        assert isinstance(tokens, list)
        assert len(tokens) > 0

    def test_tokenize_very_long_text(self):
        tokens = self.preprocessor.tokenize(MOCK_DATA[6])
        assert isinstance(tokens, list)
        assert len(tokens) > 0

    def test_tokenize_non_string_raises_type_error(self):
        with pytest.raises(TypeError):
            self.preprocessor.tokenize(123)
        with pytest.raises(TypeError):
            self.preprocessor.tokenize(None)
        with pytest.raises(TypeError):
            self.preprocessor.tokenize(["list", "of", "strings"])

    def test_remove_stopwords_normal_case(self):
        tokens = ["this", "is", "a", "test", "sentence"]
        result = self.preprocessor.remove_stopwords(tokens)
        assert isinstance(result, list)
        assert "this" not in result
        assert "is" not in result
        assert "a" not in result

    def test_remove_stopwords_empty_list(self):
        result = self.preprocessor.remove_stopwords([])
        assert isinstance(result, list)
        assert len(result) == 0

    def test_remove_stopwords_non_list_raises_type_error(self):
        with pytest.raises(TypeError):
            self.preprocessor.remove_stopwords("not a list")
        with pytest.raises(TypeError):
            self.preprocessor.remove_stopwords(None)

    def test_remove_punctuation(self):
        tokens = ["Hello", "!", "How", "are", "you", "?"]
        result = self.preprocessor.remove_punctuation(tokens)
        assert isinstance(result, list)
        assert "!" not in result
        assert "?" not in result
        assert "Hello" in result

    def test_stem_tokens(self):
        tokens = ["running", "jumps", "easily"]
        result = self.preprocessor.stem_tokens(tokens)
        assert isinstance(result, list)
        assert len(result) == len(tokens)
        assert all(isinstance(token, str) for token in result)

    def test_preprocess_normal_text(self):
        result = self.preprocessor.preprocess(MOCK_DATA[0])
        assert isinstance(result, list)
        assert len(result) > 0

    def test_preprocess_empty_string(self):
        result = self.preprocessor.preprocess(MOCK_DATA[2])
        assert isinstance(result, list)
        assert len(result) == 0

    def test_preprocess_special_symbols(self):
        result = self.preprocessor.preprocess(MOCK_DATA[3])
        assert isinstance(result, list)
        assert len(result) == 0

    def test_preprocess_non_string_raises_type_error(self):
        with pytest.raises(TypeError):
            self.preprocessor.preprocess(12345)
        with pytest.raises(TypeError):
            self.preprocessor.preprocess(None)

    def test_preprocess_batch_normal_case(self):
        texts = MOCK_DATA[:3]
        results = self.preprocessor.preprocess_batch(texts)
        assert isinstance(results, list)
        assert len(results) == len(texts)
        assert all(isinstance(r, list) for r in results)

    def test_preprocess_batch_empty_list(self):
        results = self.preprocessor.preprocess_batch([])
        assert isinstance(results, list)
        assert len(results) == 0

    def test_preprocess_batch_non_list_raises_type_error(self):
        with pytest.raises(TypeError):
            self.preprocessor.preprocess_batch("not a list")
        with pytest.raises(TypeError):
            self.preprocessor.preprocess_batch(None)

    def test_tokenize_chinese_text_no_crash(self):
        tokens = self.preprocessor.tokenize(MOCK_DATA[10])
        assert isinstance(tokens, list)

    def test_tokenize_arabic_text_no_crash(self):
        tokens = self.preprocessor.tokenize(MOCK_DATA[12])
        assert isinstance(tokens, list)

    def test_tokenize_emoji_no_crash(self):
        tokens = self.preprocessor.tokenize(MOCK_DATA[13])
        assert isinstance(tokens, list)

    def test_tokenize_mixed_multilingual_no_crash(self):
        tokens = self.preprocessor.tokenize(MOCK_DATA[14])
        assert isinstance(tokens, list)

    def test_preprocess_chinese_text_no_crash(self):
        result = self.preprocessor.preprocess(MOCK_DATA[11])
        assert isinstance(result, list)

    def test_preprocess_emoji_only_no_crash(self):
        result = self.preprocessor.preprocess(MOCK_DATA[15])
        assert isinstance(result, list)

    def test_preprocess_batch_multilingual_no_crash(self):
        multilingual_texts = MOCK_DATA[10:16]
        results = self.preprocessor.preprocess_batch(multilingual_texts)
        assert isinstance(results, list)
        assert len(results) == len(multilingual_texts)


class TestTextClassifier:
    def setup_method(self):
        self.classifier = TextClassifier()
        self.train_texts = [
            "Machine learning is great",
            "Python programming is fun",
            "Natural language processing",
            "Deep learning networks",
            "Data science techniques"
        ]
        self.train_labels = [0, 1, 0, 1, 0]

    def test_build_dummy_model(self):
        self.classifier.build_dummy_model()
        assert self.classifier.pipeline is not None

    def test_fit_normal_case(self):
        self.classifier.fit(self.train_texts, self.train_labels)
        assert self.classifier.is_trained is True

    def test_fit_empty_list_raises_value_error(self):
        with pytest.raises(ValueError):
            self.classifier.fit([], [])

    def test_fit_non_list_raises_type_error(self):
        with pytest.raises(TypeError):
            self.classifier.fit("not a list", [])

    def test_predict_untrained_raises_value_error(self):
        with pytest.raises(ValueError):
            self.classifier.predict(["test text"])

    def test_predict_return_type(self):
        self.classifier.fit(self.train_texts, self.train_labels)
        predictions = self.classifier.predict(MOCK_DATA[:3])
        assert isinstance(predictions, list)
        assert len(predictions) == 3
        assert all(isinstance(pred, (int, np.integer)) for pred in predictions)

    def test_predict_empty_list(self):
        self.classifier.fit(self.train_texts, self.train_labels)
        predictions = self.classifier.predict([])
        assert isinstance(predictions, list)
        assert len(predictions) == 0

    def test_predict_non_list_raises_type_error(self):
        self.classifier.fit(self.train_texts, self.train_labels)
        with pytest.raises(TypeError):
            self.classifier.predict("not a list")

    def test_predict_single_return_type(self):
        self.classifier.fit(self.train_texts, self.train_labels)
        prediction = self.classifier.predict_single(MOCK_DATA[0])
        assert isinstance(prediction, (int, np.integer))

    def test_predict_single_untrained_raises_value_error(self):
        with pytest.raises(ValueError):
            self.classifier.predict_single("test text")

    def test_predict_single_non_string_raises_type_error(self):
        self.classifier.fit(self.train_texts, self.train_labels)
        with pytest.raises(TypeError):
            self.classifier.predict_single(123)
        with pytest.raises(TypeError):
            self.classifier.predict_single(None)

    def test_predict_with_edge_case_texts(self):
        self.classifier.fit(self.train_texts, self.train_labels)
        test_texts = [MOCK_DATA[2], MOCK_DATA[3], MOCK_DATA[5], MOCK_DATA[6]]
        predictions = self.classifier.predict(test_texts)
        assert isinstance(predictions, list)
        assert len(predictions) == len(test_texts)
        assert all(isinstance(pred, (int, np.integer)) for pred in predictions)

    def test_predict_proba_return_type(self):
        self.classifier.fit(self.train_texts, self.train_labels)
        probabilities = self.classifier.predict_proba(MOCK_DATA[:3])
        assert isinstance(probabilities, list)
        assert len(probabilities) == 3
        assert all(isinstance(prob, list) for prob in probabilities)
        assert all(isinstance(p, (float, np.floating)) for prob in probabilities for p in prob)

    def test_predict_proba_probability_sum(self):
        self.classifier.fit(self.train_texts, self.train_labels)
        probabilities = self.classifier.predict_proba([MOCK_DATA[0]])
        assert len(probabilities[0]) >= 2
        total_prob = sum(probabilities[0])
        assert abs(total_prob - 1.0) < 1e-6

    def test_predict_proba_untrained_raises_value_error(self):
        with pytest.raises(ValueError):
            self.classifier.predict_proba(["test text"])

    def test_predict_proba_empty_list(self):
        self.classifier.fit(self.train_texts, self.train_labels)
        probabilities = self.classifier.predict_proba([])
        assert isinstance(probabilities, list)
        assert len(probabilities) == 0

    def test_predict_proba_non_list_raises_type_error(self):
        self.classifier.fit(self.train_texts, self.train_labels)
        with pytest.raises(TypeError):
            self.classifier.predict_proba("not a list")

    def test_predict_proba_single_return_type(self):
        self.classifier.fit(self.train_texts, self.train_labels)
        probabilities = self.classifier.predict_proba_single(MOCK_DATA[0])
        assert isinstance(probabilities, list)
        assert all(isinstance(p, (float, np.floating)) for p in probabilities)

    def test_predict_proba_single_untrained_raises_value_error(self):
        with pytest.raises(ValueError):
            self.classifier.predict_proba_single("test text")

    def test_predict_proba_single_non_string_raises_type_error(self):
        self.classifier.fit(self.train_texts, self.train_labels)
        with pytest.raises(TypeError):
            self.classifier.predict_proba_single(123)
        with pytest.raises(TypeError):
            self.classifier.predict_proba_single(None)

    def test_predict_proba_with_multilingual_texts_no_crash(self):
        self.classifier.fit(self.train_texts, self.train_labels)
        test_texts = MOCK_DATA[10:16]
        probabilities = self.classifier.predict_proba(test_texts)
        assert isinstance(probabilities, list)
        assert len(probabilities) == len(test_texts)
