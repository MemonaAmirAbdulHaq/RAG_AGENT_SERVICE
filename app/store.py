from dataclasses import dataclass

from app.embedding import HashingEmbedder


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    text: str


class InMemoryVectorStore:

    def __init__(self, embedder: HashingEmbedder):
        self.embedder = embedder
        self.items = []

    def add(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            vector = self.embedder.embed(chunk.text)
            self.items.append((chunk, vector))

    def search(
        self,
        query: str,
        k: int = 3
    ) -> list[tuple[Chunk, float]]:

        if k <= 0:
            return []

        query_vector = self.embedder.embed(query)

        results = []

        for chunk, vector in self.items:

            score = sum(
                query_value * chunk_value
                for query_value, chunk_value
                in zip(query_vector, vector)
            )

            results.append((chunk, score))

        results.sort(key=lambda item: (-item[1], item[0].id))

        return results[:k]