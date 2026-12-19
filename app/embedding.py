import hashlib
import math
import re


STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on",
    "is", "are", "it", "for", "you", "your", "we", "can",
    "i", "do", "how", "what", "my", "be", "if", "with"
}


class HashingEmbedder:

    def __init__(self, dim: int = 256):
        if dim <= 0:
            raise ValueError("dim must be greater than 0")

        self.dim = dim

    def embed(self, text: str) -> list[float]:

        vector = [0.0] * self.dim

        tokens = re.findall(r"[a-z0-9]+", text.lower())

        for token in tokens:

            if token in STOPWORDS:
                continue

            token_hash = hashlib.md5(
                token.encode("utf-8")
            ).hexdigest()

            index = int(token_hash, 16) % self.dim

            vector[index] += 1.0

        magnitude = math.sqrt(sum(value * value for value in vector))

        if magnitude == 0:
            return vector

        return [value / magnitude for value in vector]