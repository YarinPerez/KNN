import unittest
import nltk
import spacy
from text_categorizer.preprocessing.cleaner import clean_text
from text_categorizer.preprocessing.tokenizer import tokenize_text
from text_categorizer.preprocessing.normalizer import normalize_text

class TestPreprocessing(unittest.TestCase):

    def test_clean_text(self):
        text = "  This is a Test Sentence with Punctuation!! and 123 numbers.  "
        cleaned_text = clean_text(text)
        self.assertEqual(cleaned_text, "this is a test sentence with punctuation and 123 numbers")

    def test_tokenize_text(self):
        try:
            nltk.data.find('tokenizers/punkt')
        except nltk.downloader.DownloadError:
            self.skipTest("NLTK 'punkt' model not found. Skipping test.")
        text = "This is a test sentence."
        tokens = tokenize_text(text)
        self.assertEqual(tokens, ['This', 'is', 'a', 'test', 'sentence', '.'])

    def test_normalize_text(self):
        try:
            nltk.data.find('corpora/stopwords')
        except nltk.downloader.DownloadError:
            self.skipTest("NLTK 'stopwords' corpus not found. Skipping test.")
        try:
            spacy.load("en_core_web_sm")
        except OSError:
            self.skipTest("Spacy 'en_core_web_sm' model not found. Skipping test.")
            
        tokens = ['This', 'is', 'a', 'running', 'sentence', '.']
        normalized_tokens = normalize_text(tokens)
        self.assertEqual(normalized_tokens, ['run', 'sentence', '.'])

if __name__ == '__main__':
    unittest.main()
