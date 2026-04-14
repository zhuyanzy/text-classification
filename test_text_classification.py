# -*- coding: utf-8 -*-
"""
文本分类项目单元测试
=====================
本测试模块涵盖:
- NLTK 预处理功能测试 (分词、去停用词)
- sklearn 模型预测测试
- 边缘情况测试 (空输入、非字符串输入等)
"""

import pytest
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.dummy import DummyClassifier
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer
import nltk
import warnings

warnings.filterwarnings('ignore')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)


MOCK_DATA = [
    "This is a normal English sentence for testing.",
    "Machine learning is transforming the world of technology.",
    "",
    "Hello!!! How are you??? #NLP @testing...",
    "Short",
    "这是一个中文测试句子，用于测试多语言处理能力。",
    "12345 67890 numbers only text without letters.",
    "   ",
    "UPPERCASE LOWERCASE MixedCase Words Testing.",
    "The quick brown fox jumps over the lazy dog. " * 100,
]


class TestPreprocessing:
    """预处理模块测试类 - 测试 NLTK 分词和去停用词功能"""

    def setup_method(self):
        """每个测试方法执行前的初始化"""
        self.stemmer = SnowballStemmer("english", ignore_stopwords=True)
        self.stop_words = set(stopwords.words('english'))

    def test_tokenize_normal_text(self):
        """测试目的: 验证对正常英文文本的分词功能"""
        text = "This is a normal English sentence for testing."
        tokens = word_tokenize(text)
        assert isinstance(tokens, list), "分词结果应为列表类型"
        assert len(tokens) > 0, "分词结果不应为空"
        assert all(isinstance(token, str) for token in tokens), "所有分词结果应为字符串"

    def test_tokenize_empty_string(self):
        """测试目的: 验证对空字符串的分词处理"""
        text = ""
        tokens = word_tokenize(text)
        assert isinstance(tokens, list), "空字符串分词结果应为列表类型"
        assert len(tokens) == 0, "空字符串分词结果应为空列表"

    def test_tokenize_special_characters(self):
        """测试目的: 验证对包含特殊符号文本的分词处理"""
        text = "Hello!!! How are you??? #NLP @testing..."
        tokens = word_tokenize(text)
        assert isinstance(tokens, list), "特殊符号文本分词结果应为列表类型"
        assert len(tokens) > 0, "分词结果不应为空"
        assert "Hello" in tokens or "Hello!!!" in tokens, "应包含 Hello 单词"

    def test_tokenize_long_text(self):
        """测试目的: 验证对超长文本的分词处理能力"""
        text = "The quick brown fox jumps over the lazy dog. " * 100
        tokens = word_tokenize(text)
        assert isinstance(tokens, list), "超长文本分词结果应为列表类型"
        assert len(tokens) > 100, "超长文本应产生大量分词结果"

    def test_remove_stopwords_normal_text(self):
        """测试目的: 验证去停用词功能对正常文本的处理"""
        text = "This is a normal English sentence for testing."
        tokens = word_tokenize(text)
        filtered_tokens = [w for w in tokens if w.lower() not in self.stop_words]
        assert isinstance(filtered_tokens, list), "去停用词结果应为列表类型"
        assert "is" not in [t.lower() for t in filtered_tokens], "停用词 'is' 应被移除"
        assert "a" not in [t.lower() for t in filtered_tokens], "停用词 'a' 应被移除"

    def test_remove_stopwords_empty_input(self):
        """测试目的: 验证去停用词功能对空输入的处理"""
        tokens = []
        filtered_tokens = [w for w in tokens if w.lower() not in self.stop_words]
        assert isinstance(filtered_tokens, list), "空输入去停用词结果应为列表类型"
        assert len(filtered_tokens) == 0, "空输入去停用词结果应为空列表"

    def test_stemming_functionality(self):
        """测试目的: 验证词干提取功能"""
        words = ["running", "runs", "ran", "easily", "fairly"]
        stemmed = [self.stemmer.stem(word) for word in words]
        assert isinstance(stemmed, list), "词干提取结果应为列表类型"
        assert len(stemmed) == len(words), "词干提取结果数量应与输入一致"
        assert all(isinstance(s, str) for s in stemmed), "所有词干提取结果应为字符串"

    def test_count_vectorizer_basic(self):
        """测试目的: 验证 CountVectorizer 基本功能"""
        corpus = [
            "This is the first document.",
            "This is the second document.",
            "And this is the third one.",
        ]
        vectorizer = CountVectorizer()
        X = vectorizer.fit_transform(corpus)
        assert hasattr(X, 'shape'), "向量化结果应有 shape 属性"
        assert X.shape[0] == len(corpus), "样本数应与输入一致"
        assert X.shape[1] > 0, "特征数应大于 0"

    def test_count_vectorizer_empty_list(self):
        """测试目的: 验证 CountVectorizer 对空列表的处理"""
        vectorizer = CountVectorizer()
        with pytest.raises(ValueError):
            vectorizer.fit_transform([])

    def test_count_vectorizer_with_stopwords(self):
        """测试目的: 验证 CountVectorizer 去停用词功能"""
        corpus = ["This is a test document."]
        vectorizer = CountVectorizer(stop_words='english')
        X = vectorizer.fit_transform(corpus)
        feature_names = vectorizer.get_feature_names_out()
        assert "this" not in feature_names, "停用词 'this' 不应出现在特征中"
        assert "is" not in feature_names, "停用词 'is' 不应出现在特征中"

    def test_tfidf_transformer_basic(self):
        """测试目的: 验证 TfidfTransformer 基本功能"""
        corpus = [
            "This is the first document.",
            "This is the second document.",
        ]
        count_vect = CountVectorizer()
        X_counts = count_vect.fit_transform(corpus)
        tfidf_transformer = TfidfTransformer()
        X_tfidf = tfidf_transformer.fit_transform(X_counts)
        assert hasattr(X_tfidf, 'shape'), "TF-IDF 结果应有 shape 属性"
        assert X_tfidf.shape == X_counts.shape, "TF-IDF 结果形状应与计数矩阵一致"


class TestModelPrediction:
    """模型预测测试类 - 测试 sklearn 模型预测功能"""

    def setup_method(self):
        """每个测试方法执行前的初始化 - 创建模拟训练数据和模型"""
        self.train_data = [
            "I love this movie, it is great!",
            "This film is terrible and boring.",
            "Amazing performance by the actors.",
            "Worst movie I have ever seen.",
            "Highly recommended, excellent story.",
            "Not worth watching, waste of time.",
        ]
        self.train_labels = [1, 0, 1, 0, 1, 0]

        self.pipeline = Pipeline([
            ('vect', CountVectorizer()),
            ('tfidf', TfidfTransformer()),
            ('clf', MultinomialNB())
        ])
        self.pipeline.fit(self.train_data, self.train_labels)

        self.dummy_clf = DummyClassifier(strategy='most_frequent')
        X_dummy = np.array([[0], [1], [2], [3], [4], [5]])
        self.dummy_clf.fit(X_dummy, self.train_labels)

    def test_predict_returns_correct_type(self):
        """测试目的: 验证 predict 方法返回正确的标签类型 (numpy 数组)"""
        test_data = ["This is a great movie!"]
        predictions = self.pipeline.predict(test_data)
        assert isinstance(predictions, np.ndarray), "预测结果应为 numpy 数组"

    def test_predict_returns_correct_shape(self):
        """测试目的: 验证 predict 方法返回正确的形状"""
        test_data = ["This is a great movie!", "Terrible film."]
        predictions = self.pipeline.predict(test_data)
        assert predictions.shape == (len(test_data),), "预测结果形状应与输入样本数一致"

    def test_predict_returns_valid_labels(self):
        """测试目的: 验证 predict 方法返回有效的标签值"""
        test_data = ["This is a great movie!"]
        predictions = self.pipeline.predict(test_data)
        assert all(pred in [0, 1] for pred in predictions), "预测标签应为 0 或 1"

    def test_predict_proba_returns_correct_type(self):
        """测试目的: 验证 predict_proba 方法返回正确的概率类型"""
        test_data = ["This is a great movie!"]
        proba = self.pipeline.predict_proba(test_data)
        assert isinstance(proba, np.ndarray), "概率预测结果应为 numpy 数组"
        assert proba.shape[1] == 2, "二分类问题应有 2 个概率值"

    def test_predict_proba_sums_to_one(self):
        """测试目的: 验证 predict_proba 返回的概率和为 1"""
        test_data = ["This is a great movie!", "Terrible film."]
        proba = self.pipeline.predict_proba(test_data)
        for prob in proba:
            assert abs(sum(prob) - 1.0) < 1e-6, "概率和应接近 1"

    def test_dummy_classifier_predict_type(self):
        """测试目的: 验证 DummyClassifier predict 方法返回正确的标签类型"""
        X_test = np.array([[6], [7]])
        predictions = self.dummy_clf.predict(X_test)
        assert isinstance(predictions, np.ndarray), "DummyClassifier 预测结果应为 numpy 数组"

    def test_pipeline_with_multiple_samples(self):
        """测试目的: 验证模型对多个样本的批量预测能力"""
        test_data = [
            "I love this movie, it is great!",
            "This film is terrible and boring.",
            "Amazing performance by the actors.",
        ]
        predictions = self.pipeline.predict(test_data)
        assert len(predictions) == len(test_data), "预测结果数量应与输入样本数一致"

    def test_pipeline_predict_with_mock_data(self):
        """测试目的: 验证模型对 MOCK_DATA 中正常文本的预测能力"""
        normal_texts = [text for text in MOCK_DATA if text.strip() and text.isascii()]
        if len(normal_texts) > 0:
            predictions = self.pipeline.predict(normal_texts[:3])
            assert isinstance(predictions, np.ndarray), "预测结果应为 numpy 数组"
            assert len(predictions) == min(3, len(normal_texts)), "预测结果数量应正确"


class TestEdgeCases:
    """边缘情况测试类 - 测试空列表、非字符串输入等异常情况"""

    def setup_method(self):
        """每个测试方法执行前的初始化"""
        self.pipeline = Pipeline([
            ('vect', CountVectorizer()),
            ('tfidf', TfidfTransformer()),
            ('clf', MultinomialNB())
        ])
        train_data = ["Positive text.", "Negative text."]
        train_labels = [1, 0]
        self.pipeline.fit(train_data, train_labels)

    def test_empty_list_input(self):
        """测试目的: 验证对空列表输入的处理 (应抛出异常)"""
        with pytest.raises(ValueError):
            self.pipeline.predict([])

    def test_whitespace_only_input(self):
        """测试目的: 验证对仅包含空白字符输入的处理"""
        result = self.pipeline.predict(["   "])
        assert isinstance(result, np.ndarray), "空白输入预测结果应为 numpy 数组"

    def test_non_string_input_integer(self):
        """测试目的: 验证对整数输入的处理 (应抛出异常或正确处理)"""
        with pytest.raises((TypeError, AttributeError, ValueError)):
            self.pipeline.predict([123])

    def test_non_string_input_none(self):
        """测试目的: 验证对 None 输入的处理 (应抛出异常)"""
        with pytest.raises((TypeError, AttributeError)):
            self.pipeline.predict([None])

    def test_non_string_input_list(self):
        """测试目的: 验证对列表类型输入的处理 (应抛出异常)"""
        with pytest.raises((TypeError, AttributeError)):
            self.pipeline.predict([["nested", "list"]])

    def test_mixed_valid_invalid_input(self):
        """测试目的: 验证对混合有效/无效输入的处理"""
        with pytest.raises((TypeError, AttributeError)):
            self.pipeline.predict(["Valid text", 123, None])

    def test_unicode_text_input(self):
        """测试目的: 验证对 Unicode 文本 (如中文) 的处理"""
        chinese_text = "这是一个中文测试句子"
        result = self.pipeline.predict([chinese_text])
        assert isinstance(result, np.ndarray), "Unicode 文本预测结果应为 numpy 数组"

    def test_special_characters_only(self):
        """测试目的: 验证对仅包含特殊字符文本的处理"""
        special_text = "!!!@@@###$$$%%%"
        result = self.pipeline.predict([special_text])
        assert isinstance(result, np.ndarray), "特殊字符文本预测结果应为 numpy 数组"

    def test_very_long_single_word(self):
        """测试目的: 验证对超长单词的处理"""
        long_word = "a" * 1000
        result = self.pipeline.predict([long_word])
        assert isinstance(result, np.ndarray), "超长单词预测结果应为 numpy 数组"

    def test_numeric_only_input(self):
        """测试目的: 验证对仅包含数字的文本的处理"""
        numeric_text = "12345 67890 11111"
        result = self.pipeline.predict([numeric_text])
        assert isinstance(result, np.ndarray), "数字文本预测结果应为 numpy 数组"


class TestMockDataValidation:
    """模拟数据验证测试类 - 验证 MOCK_DATA 的完整性"""

    def test_mock_data_is_list(self):
        """测试目的: 验证 MOCK_DATA 是列表类型"""
        assert isinstance(MOCK_DATA, list), "MOCK_DATA 应为列表类型"

    def test_mock_data_length(self):
        """测试目的: 验证 MOCK_DATA 包含 5-10 条数据"""
        assert 5 <= len(MOCK_DATA) <= 10, "MOCK_DATA 应包含 5-10 条数据"

    def test_mock_data_contains_empty_string(self):
        """测试目的: 验证 MOCK_DATA 包含空字符串"""
        assert "" in MOCK_DATA, "MOCK_DATA 应包含空字符串"

    def test_mock_data_contains_special_characters(self):
        """测试目的: 验证 MOCK_DATA 包含特殊符号文本"""
        has_special = any("!" in text or "@" in text or "#" in text for text in MOCK_DATA)
        assert has_special, "MOCK_DATA 应包含特殊符号文本"

    def test_mock_data_all_elements_are_strings(self):
        """测试目的: 验证 MOCK_DATA 所有元素都是字符串类型"""
        assert all(isinstance(text, str) for text in MOCK_DATA), "MOCK_DATA 所有元素应为字符串"

    def test_mock_data_contains_long_text(self):
        """测试目的: 验证 MOCK_DATA 包含超长文本"""
        has_long = any(len(text) > 500 for text in MOCK_DATA)
        assert has_long, "MOCK_DATA 应包含超长文本"


class TestIntegration:
    """集成测试类 - 测试完整流程"""

    def test_full_pipeline_workflow(self):
        """测试目的: 验证完整的文本分类流程 (向量化 -> TF-IDF -> 预测)"""
        train_data = [
            "Positive review: great movie.",
            "Negative review: terrible movie.",
            "Positive: excellent film.",
            "Negative: waste of time.",
        ]
        train_labels = [1, 0, 1, 0]

        pipeline = Pipeline([
            ('vect', CountVectorizer()),
            ('tfidf', TfidfTransformer()),
            ('clf', MultinomialNB())
        ])

        pipeline.fit(train_data, train_labels)

        test_data = ["This is a great movie!"]
        predictions = pipeline.predict(test_data)
        proba = pipeline.predict_proba(test_data)

        assert isinstance(predictions, np.ndarray), "预测结果应为 numpy 数组"
        assert isinstance(proba, np.ndarray), "概率结果应为 numpy 数组"
        assert predictions[0] in [0, 1], "预测标签应为 0 或 1"

    def test_pipeline_with_stemmed_vectorizer(self):
        """测试目的: 验证带词干提取的完整流程"""
        from nltk.stem.snowball import SnowballStemmer

        stemmer = SnowballStemmer("english", ignore_stopwords=True)

        class StemmedCountVectorizer(CountVectorizer):
            def build_analyzer(self):
                analyzer = super(StemmedCountVectorizer, self).build_analyzer()
                return lambda doc: ([stemmer.stem(w) for w in analyzer(doc)])

        train_data = [
            "running runs ran",
            "walking walks walked",
        ]
        train_labels = [0, 1]

        pipeline = Pipeline([
            ('vect', StemmedCountVectorizer()),
            ('tfidf', TfidfTransformer()),
            ('clf', MultinomialNB())
        ])

        pipeline.fit(train_data, train_labels)

        test_data = ["running fast"]
        predictions = pipeline.predict(test_data)

        assert isinstance(predictions, np.ndarray), "带词干提取的预测结果应为 numpy 数组"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
