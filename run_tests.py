# -*- coding: utf-8 -*-
"""
测试运行脚本
用于运行单元测试并生成测试报告
"""

import sys
import io
import contextlib
import traceback
from datetime import datetime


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


class TestRunner:
    """测试运行器类"""
    
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors = 0
        self.skipped = 0
        self.results = []
    
    def run_test(self, test_func, test_name):
        """运行单个测试函数"""
        try:
            test_func()
            self.passed += 1
            self.results.append({
                'name': test_name,
                'status': 'PASSED',
                'message': ''
            })
            print(f"  [PASSED] {test_name}")
        except AssertionError as e:
            self.failed += 1
            self.results.append({
                'name': test_name,
                'status': 'FAILED',
                'message': str(e)
            })
            print(f"  [FAILED] {test_name}: {e}")
        except Exception as e:
            self.errors += 1
            self.results.append({
                'name': test_name,
                'status': 'ERROR',
                'message': str(e)
            })
            print(f"  [ERROR] {test_name}: {e}")
    
    def generate_report(self):
        """生成测试报告"""
        total = self.passed + self.failed + self.errors + self.skipped
        pass_rate = (self.passed / total * 100) if total > 0 else 0
        
        report = f"""
================================================================================
                          单元测试报告
================================================================================
生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

测试统计:
  - 总测试数: {total}
  - 通过: {self.passed}
  - 失败: {self.failed}
  - 错误: {self.errors}
  - 跳过: {self.skipped}
  - 通过率: {pass_rate:.1f}%

================================================================================
                          详细测试结果
================================================================================
"""
        for result in self.results:
            status_icon = {
                'PASSED': '✓',
                'FAILED': '✗',
                'ERROR': '!',
                'SKIPPED': '○'
            }.get(result['status'], '?')
            report += f"\n[{status_icon}] {result['status']}: {result['name']}"
            if result['message']:
                report += f"\n    消息: {result['message']}"
        
        report += f"""
================================================================================
                          测试覆盖范围
================================================================================
1. 预处理模块测试 (TestPreprocessing):
   - NLTK 分词功能测试
   - 停用词移除功能测试
   - 词干提取功能测试
   - CountVectorizer 测试
   - TfidfTransformer 测试

2. 模型预测测试 (TestModelPrediction):
   - predict 方法返回类型测试
   - predict_proba 方法测试
   - DummyClassifier 测试
   - 批量预测测试

3. 边缘情况测试 (TestEdgeCases):
   - 空列表输入测试
   - 非字符串输入测试
   - Unicode 文本测试
   - 特殊字符测试

4. 模拟数据验证测试 (TestMockDataValidation):
   - MOCK_DATA 完整性验证

5. 集成测试 (TestIntegration):
   - 完整流程测试
   - 带词干提取的流程测试

================================================================================
"""
        return report


def main():
    """主测试函数"""
    print("\n" + "=" * 80)
    print("开始运行单元测试...")
    print("=" * 80 + "\n")
    
    runner = TestRunner()
    
    print("\n[1] 预处理模块测试")
    print("-" * 40)
    
    try:
        import nltk
        from nltk.tokenize import word_tokenize
        from nltk.corpus import stopwords
        from nltk.stem.snowball import SnowballStemmer
        from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
        
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
            nltk.download('punkt_tab', quiet=True)
        
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords', quiet=True)
        
        stemmer = SnowballStemmer("english", ignore_stopwords=True)
        stop_words = set(stopwords.words('english'))
        
        def test_tokenize_normal_text():
            text = "This is a normal English sentence for testing."
            tokens = word_tokenize(text)
            assert isinstance(tokens, list), "分词结果应为列表类型"
            assert len(tokens) > 0, "分词结果不应为空"
            assert all(isinstance(token, str) for token in tokens), "所有分词结果应为字符串"
        
        runner.run_test(test_tokenize_normal_text, "test_tokenize_normal_text")
        
        def test_tokenize_empty_string():
            text = ""
            tokens = word_tokenize(text)
            assert isinstance(tokens, list), "空字符串分词结果应为列表类型"
            assert len(tokens) == 0, "空字符串分词结果应为空列表"
        
        runner.run_test(test_tokenize_empty_string, "test_tokenize_empty_string")
        
        def test_tokenize_special_characters():
            text = "Hello!!! How are you??? #NLP @testing..."
            tokens = word_tokenize(text)
            assert isinstance(tokens, list), "特殊符号文本分词结果应为列表类型"
            assert len(tokens) > 0, "分词结果不应为空"
        
        runner.run_test(test_tokenize_special_characters, "test_tokenize_special_characters")
        
        def test_tokenize_long_text():
            text = "The quick brown fox jumps over the lazy dog. " * 100
            tokens = word_tokenize(text)
            assert isinstance(tokens, list), "超长文本分词结果应为列表类型"
            assert len(tokens) > 100, "超长文本应产生大量分词结果"
        
        runner.run_test(test_tokenize_long_text, "test_tokenize_long_text")
        
        def test_remove_stopwords_normal_text():
            text = "This is a normal English sentence for testing."
            tokens = word_tokenize(text)
            filtered_tokens = [w for w in tokens if w.lower() not in stop_words]
            assert isinstance(filtered_tokens, list), "去停用词结果应为列表类型"
            assert "is" not in [t.lower() for t in filtered_tokens], "停用词 'is' 应被移除"
        
        runner.run_test(test_remove_stopwords_normal_text, "test_remove_stopwords_normal_text")
        
        def test_remove_stopwords_empty_input():
            tokens = []
            filtered_tokens = [w for w in tokens if w.lower() not in stop_words]
            assert isinstance(filtered_tokens, list), "空输入去停用词结果应为列表类型"
            assert len(filtered_tokens) == 0, "空输入去停用词结果应为空列表"
        
        runner.run_test(test_remove_stopwords_empty_input, "test_remove_stopwords_empty_input")
        
        def test_stemming_functionality():
            words = ["running", "runs", "ran", "easily", "fairly"]
            stemmed = [stemmer.stem(word) for word in words]
            assert isinstance(stemmed, list), "词干提取结果应为列表类型"
            assert len(stemmed) == len(words), "词干提取结果数量应与输入一致"
        
        runner.run_test(test_stemming_functionality, "test_stemming_functionality")
        
        def test_count_vectorizer_basic():
            corpus = [
                "This is the first document.",
                "This is the second document.",
                "And this is the third one.",
            ]
            vectorizer = CountVectorizer()
            X = vectorizer.fit_transform(corpus)
            assert hasattr(X, 'shape'), "向量化结果应有 shape 属性"
            assert X.shape[0] == len(corpus), "样本数应与输入一致"
        
        runner.run_test(test_count_vectorizer_basic, "test_count_vectorizer_basic")
        
        def test_count_vectorizer_empty_list():
            vectorizer = CountVectorizer()
            try:
                vectorizer.fit_transform([])
                assert False, "应抛出 ValueError"
            except ValueError:
                pass
        
        runner.run_test(test_count_vectorizer_empty_list, "test_count_vectorizer_empty_list")
        
        def test_tfidf_transformer_basic():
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
        
        runner.run_test(test_tfidf_transformer_basic, "test_tfidf_transformer_basic")
        
    except ImportError as e:
        print(f"  [ERROR] 无法导入必要的库: {e}")
        runner.errors += 1
    
    print("\n[2] 模型预测测试")
    print("-" * 40)
    
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.dummy import DummyClassifier
        import numpy as np
        
        train_data = [
            "I love this movie, it is great!",
            "This film is terrible and boring.",
            "Amazing performance by the actors.",
            "Worst movie I have ever seen.",
            "Highly recommended, excellent story.",
            "Not worth watching, waste of time.",
        ]
        train_labels = [1, 0, 1, 0, 1, 0]
        
        pipeline = Pipeline([
            ('vect', CountVectorizer()),
            ('tfidf', TfidfTransformer()),
            ('clf', MultinomialNB())
        ])
        pipeline.fit(train_data, train_labels)
        
        dummy_clf = DummyClassifier(strategy='most_frequent')
        X_dummy = np.array([[0], [1], [2], [3], [4], [5]])
        dummy_clf.fit(X_dummy, train_labels)
        
        def test_predict_returns_correct_type():
            test_data = ["This is a great movie!"]
            predictions = pipeline.predict(test_data)
            assert isinstance(predictions, np.ndarray), "预测结果应为 numpy 数组"
        
        runner.run_test(test_predict_returns_correct_type, "test_predict_returns_correct_type")
        
        def test_predict_returns_correct_shape():
            test_data = ["This is a great movie!", "Terrible film."]
            predictions = pipeline.predict(test_data)
            assert predictions.shape == (len(test_data),), "预测结果形状应与输入样本数一致"
        
        runner.run_test(test_predict_returns_correct_shape, "test_predict_returns_correct_shape")
        
        def test_predict_returns_valid_labels():
            test_data = ["This is a great movie!"]
            predictions = pipeline.predict(test_data)
            assert all(pred in [0, 1] for pred in predictions), "预测标签应为 0 或 1"
        
        runner.run_test(test_predict_returns_valid_labels, "test_predict_returns_valid_labels")
        
        def test_predict_proba_returns_correct_type():
            test_data = ["This is a great movie!"]
            proba = pipeline.predict_proba(test_data)
            assert isinstance(proba, np.ndarray), "概率预测结果应为 numpy 数组"
            assert proba.shape[1] == 2, "二分类问题应有 2 个概率值"
        
        runner.run_test(test_predict_proba_returns_correct_type, "test_predict_proba_returns_correct_type")
        
        def test_predict_proba_sums_to_one():
            test_data = ["This is a great movie!", "Terrible film."]
            proba = pipeline.predict_proba(test_data)
            for prob in proba:
                assert abs(sum(prob) - 1.0) < 1e-6, "概率和应接近 1"
        
        runner.run_test(test_predict_proba_sums_to_one, "test_predict_proba_sums_to_one")
        
        def test_dummy_classifier_predict_type():
            X_test = np.array([[6], [7]])
            predictions = dummy_clf.predict(X_test)
            assert isinstance(predictions, np.ndarray), "DummyClassifier 预测结果应为 numpy 数组"
        
        runner.run_test(test_dummy_classifier_predict_type, "test_dummy_classifier_predict_type")
        
        def test_pipeline_with_multiple_samples():
            test_data = [
                "I love this movie, it is great!",
                "This film is terrible and boring.",
                "Amazing performance by the actors.",
            ]
            predictions = pipeline.predict(test_data)
            assert len(predictions) == len(test_data), "预测结果数量应与输入样本数一致"
        
        runner.run_test(test_pipeline_with_multiple_samples, "test_pipeline_with_multiple_samples")
        
    except ImportError as e:
        print(f"  [ERROR] 无法导入必要的库: {e}")
        runner.errors += 1
    
    print("\n[3] 边缘情况测试")
    print("-" * 40)
    
    try:
        def test_empty_list_input():
            try:
                pipeline.predict([])
                assert False, "应抛出 ValueError"
            except ValueError:
                pass
        
        runner.run_test(test_empty_list_input, "test_empty_list_input")
        
        def test_whitespace_only_input():
            result = pipeline.predict(["   "])
            assert isinstance(result, np.ndarray), "空白输入预测结果应为 numpy 数组"
        
        runner.run_test(test_whitespace_only_input, "test_whitespace_only_input")
        
        def test_non_string_input_integer():
            try:
                pipeline.predict([123])
                assert False, "应抛出异常"
            except (TypeError, AttributeError, ValueError):
                pass
        
        runner.run_test(test_non_string_input_integer, "test_non_string_input_integer")
        
        def test_non_string_input_none():
            try:
                pipeline.predict([None])
                assert False, "应抛出异常"
            except (TypeError, AttributeError):
                pass
        
        runner.run_test(test_non_string_input_none, "test_non_string_input_none")
        
        def test_non_string_input_list():
            try:
                pipeline.predict([["nested", "list"]])
                assert False, "应抛出异常"
            except (TypeError, AttributeError):
                pass
        
        runner.run_test(test_non_string_input_list, "test_non_string_input_list")
        
        def test_unicode_text_input():
            chinese_text = "这是一个中文测试句子"
            result = pipeline.predict([chinese_text])
            assert isinstance(result, np.ndarray), "Unicode 文本预测结果应为 numpy 数组"
        
        runner.run_test(test_unicode_text_input, "test_unicode_text_input")
        
        def test_special_characters_only():
            special_text = "!!!@@@###$$$%%%"
            result = pipeline.predict([special_text])
            assert isinstance(result, np.ndarray), "特殊字符文本预测结果应为 numpy 数组"
        
        runner.run_test(test_special_characters_only, "test_special_characters_only")
        
        def test_very_long_single_word():
            long_word = "a" * 1000
            result = pipeline.predict([long_word])
            assert isinstance(result, np.ndarray), "超长单词预测结果应为 numpy 数组"
        
        runner.run_test(test_very_long_single_word, "test_very_long_single_word")
        
        def test_numeric_only_input():
            numeric_text = "12345 67890 11111"
            result = pipeline.predict([numeric_text])
            assert isinstance(result, np.ndarray), "数字文本预测结果应为 numpy 数组"
        
        runner.run_test(test_numeric_only_input, "test_numeric_only_input")
        
    except Exception as e:
        print(f"  [ERROR] 边缘情况测试出错: {e}")
        runner.errors += 1
    
    print("\n[4] 模拟数据验证测试")
    print("-" * 40)
    
    def test_mock_data_is_list():
        assert isinstance(MOCK_DATA, list), "MOCK_DATA 应为列表类型"
    
    runner.run_test(test_mock_data_is_list, "test_mock_data_is_list")
    
    def test_mock_data_length():
        assert 5 <= len(MOCK_DATA) <= 10, "MOCK_DATA 应包含 5-10 条数据"
    
    runner.run_test(test_mock_data_length, "test_mock_data_length")
    
    def test_mock_data_contains_empty_string():
        assert "" in MOCK_DATA, "MOCK_DATA 应包含空字符串"
    
    runner.run_test(test_mock_data_contains_empty_string, "test_mock_data_contains_empty_string")
    
    def test_mock_data_contains_special_characters():
        has_special = any("!" in text or "@" in text or "#" in text for text in MOCK_DATA)
        assert has_special, "MOCK_DATA 应包含特殊符号文本"
    
    runner.run_test(test_mock_data_contains_special_characters, "test_mock_data_contains_special_characters")
    
    def test_mock_data_all_elements_are_strings():
        assert all(isinstance(text, str) for text in MOCK_DATA), "MOCK_DATA 所有元素应为字符串"
    
    runner.run_test(test_mock_data_all_elements_are_strings, "test_mock_data_all_elements_are_strings")
    
    def test_mock_data_contains_long_text():
        has_long = any(len(text) > 500 for text in MOCK_DATA)
        assert has_long, "MOCK_DATA 应包含超长文本"
    
    runner.run_test(test_mock_data_contains_long_text, "test_mock_data_contains_long_text")
    
    print("\n[5] 集成测试")
    print("-" * 40)
    
    try:
        def test_full_pipeline_workflow():
            train_data = [
                "Positive review: great movie.",
                "Negative review: terrible movie.",
                "Positive: excellent film.",
                "Negative: waste of time.",
            ]
            train_labels = [1, 0, 1, 0]
            
            pipe = Pipeline([
                ('vect', CountVectorizer()),
                ('tfidf', TfidfTransformer()),
                ('clf', MultinomialNB())
            ])
            
            pipe.fit(train_data, train_labels)
            
            test_data = ["This is a great movie!"]
            predictions = pipe.predict(test_data)
            proba = pipe.predict_proba(test_data)
            
            assert isinstance(predictions, np.ndarray), "预测结果应为 numpy 数组"
            assert isinstance(proba, np.ndarray), "概率结果应为 numpy 数组"
            assert predictions[0] in [0, 1], "预测标签应为 0 或 1"
        
        runner.run_test(test_full_pipeline_workflow, "test_full_pipeline_workflow")
        
        def test_pipeline_with_stemmed_vectorizer():
            class StemmedCountVectorizer(CountVectorizer):
                def build_analyzer(self):
                    analyzer = super(StemmedCountVectorizer, self).build_analyzer()
                    return lambda doc: ([stemmer.stem(w) for w in analyzer(doc)])
            
            train_data = [
                "running runs ran",
                "walking walks walked",
            ]
            train_labels = [0, 1]
            
            pipe = Pipeline([
                ('vect', StemmedCountVectorizer()),
                ('tfidf', TfidfTransformer()),
                ('clf', MultinomialNB())
            ])
            
            pipe.fit(train_data, train_labels)
            
            test_data = ["running fast"]
            predictions = pipe.predict(test_data)
            
            assert isinstance(predictions, np.ndarray), "带词干提取的预测结果应为 numpy 数组"
        
        runner.run_test(test_pipeline_with_stemmed_vectorizer, "test_pipeline_with_stemmed_vectorizer")
        
    except Exception as e:
        print(f"  [ERROR] 集成测试出错: {e}")
        runner.errors += 1
    
    print("\n" + "=" * 80)
    print("测试完成!")
    print("=" * 80)
    
    report = runner.generate_report()
    print(report)
    
    with open('test_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    
    print("\n测试报告已保存到: test_report.txt")
    
    return runner.failed + runner.errors


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
