import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
import string
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
import numpy as np

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)


class TextPreprocessor:
    def __init__(self, language='english'):
        self.language = language
        self.stop_words = set(stopwords.words(language))
        self.stemmer = SnowballStemmer(language, ignore_stopwords=True)

    def tokenize(self, text):
        if not isinstance(text, str):
            raise TypeError("Input must be a string")
        
        if not text or text.strip() == '':
            return []
        
        tokens = word_tokenize(text)
        return tokens

    def remove_stopwords(self, tokens):
        if not isinstance(tokens, list):
            raise TypeError("Input must be a list of tokens")
        
        return [token for token in tokens if token.lower() not in self.stop_words]

    def remove_punctuation(self, tokens):
        if not isinstance(tokens, list):
            raise TypeError("Input must be a list of tokens")
        
        return [token for token in tokens if token not in string.punctuation]

    def stem_tokens(self, tokens):
        if not isinstance(tokens, list):
            raise TypeError("Input must be a list of tokens")
        
        return [self.stemmer.stem(token) for token in tokens]

    def preprocess(self, text):
        if not isinstance(text, str):
            raise TypeError("Input text must be a string")
        
        tokens = self.tokenize(text)
        tokens = self.remove_punctuation(tokens)
        tokens = self.remove_stopwords(tokens)
        tokens = self.stem_tokens(tokens)
        return tokens

    def preprocess_batch(self, texts):
        if not isinstance(texts, list):
            raise TypeError("Input must be a list of strings")
        
        return [self.preprocess(text) for text in texts]


class TextClassifier:
    def __init__(self):
        self.pipeline = None
        self.is_trained = False

    def build_dummy_model(self):
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=1000)),
            ('clf', DummyClassifier(strategy='most_frequent', random_state=42))
        ])
        return self

    def fit(self, X, y):
        if self.pipeline is None:
            self.build_dummy_model()
        
        if not isinstance(X, list):
            raise TypeError("Input X must be a list of strings")
        
        if len(X) == 0:
            raise ValueError("Input X cannot be empty")
        
        self.pipeline.fit(X, y)
        self.is_trained = True
        return self

    def predict(self, X):
        if not self.is_trained:
            raise ValueError("Model has not been trained yet. Call fit() first.")
        
        if not isinstance(X, list):
            raise TypeError("Input X must be a list of strings")
        
        predictions = self.pipeline.predict(X)
        return predictions.tolist()

    def predict_single(self, text):
        if not self.is_trained:
            raise ValueError("Model has not been trained yet. Call fit() first.")
        
        if not isinstance(text, str):
            raise TypeError("Input must be a string")
        
        prediction = self.pipeline.predict([text])[0]
        return prediction

    def predict_proba(self, X):
        if not self.is_trained:
            raise ValueError("Model has not been trained yet. Call fit() first.")
        
        if not isinstance(X, list):
            raise TypeError("Input X must be a list of strings")
        
        probabilities = self.pipeline.predict_proba(X)
        return probabilities.tolist()

    def predict_proba_single(self, text):
        if not self.is_trained:
            raise ValueError("Model has not been trained yet. Call fit() first.")
        
        if not isinstance(text, str):
            raise TypeError("Input must be a string")
        
        probabilities = self.pipeline.predict_proba([text])[0]
        return probabilities.tolist()
