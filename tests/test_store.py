from app.embedding import HashingEmbedder
from app.store import Chunk, InMemoryVectorStore


def test_search_ranks_relevant_chunk_first():
    store = InMemoryVectorStore(HashingEmbedder())

    chunks = [
        Chunk("accounts#0", "accounts", "You can reset your account password."),
        Chunk("shipping#0", "shipping", "Express shipping takes 2 to 3 days."),
        Chunk("returns#0", "returns", "Refunds take 5 working days."),
    ]

    store.add(chunks)

    results = store.search("express shipping", k=3)

    assert results[0][0].id == "shipping#0"
    assert results[0][1] >= results[1][1]


def test_results_are_sorted_by_score():
    store = InMemoryVectorStore(HashingEmbedder())

    store.add([
        Chunk("a#0", "a", "Express shipping takes two days."),
        Chunk("b#0", "b", "Account password reset instructions."),
    ])

    results = store.search("express shipping")

    scores = [score for _, score in results]

    assert scores == sorted(scores, reverse=True)


def test_ties_are_sorted_by_chunk_id():
    store = InMemoryVectorStore(HashingEmbedder())

    store.add([
        Chunk("z#0", "z", "hello world"),
        Chunk("a#0", "a", "hello world"),
    ])

    results = store.search("hello world")

    assert [chunk.id for chunk, _ in results] == ["a#0", "z#0"]


def test_search_returns_at_most_k_results():
    store = InMemoryVectorStore(HashingEmbedder())

    store.add([
        Chunk("a#0", "a", "hello world"),
        Chunk("b#0", "b", "hello there"),
        Chunk("c#0", "c", "good morning"),
    ])

    assert len(store.search("hello", k=2)) == 2


def test_empty_store_returns_empty_list():
    store = InMemoryVectorStore(HashingEmbedder())

    assert store.search("express shipping") == []