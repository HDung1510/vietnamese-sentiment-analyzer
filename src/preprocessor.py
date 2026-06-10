import re
import unicodedata


class VietnamesePreprocessor:
    def __init__(self, max_words: int = 256):
        self.max_words = max_words

    def process(self, text: str) -> str:
        text = unicodedata.normalize("NFC", str(text))
        text = re.sub(r"\s+", " ", text).strip()
        words = text.split()
        return " ".join(words[: self.max_words])

    def process_batch(self, texts: list[str]) -> list[str]:
        return [self.process(text) for text in texts]
