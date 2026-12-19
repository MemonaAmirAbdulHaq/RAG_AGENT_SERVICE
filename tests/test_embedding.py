import math

from app.embedding import HashingEmbedder


def test_embedding_has_correct_dimensions():
    embedder = HashingEmbedder(dim=256)

    vector = embedder.embed("express shipping takes 2 days")

    assert len(vector) == 256


def test_embedding_is_normalized():
    embedder = HashingEmbedder()

    vector = embedder.embed("express shipping takes 2 days")

    magnitude = math.sqrt(sum(x * x for x in vector))

    assert abs(magnitude - 1.0) < 1e-9


def test_embedding_is_deterministic():
    embedder = HashingEmbedder()

    first = embedder.embed("express shipping")
    second = embedder.embed("express shipping")

    assert first == second


def test_case_and_stopwords_do_not_change_embedding():
    embedder = HashingEmbedder()

    first = embedder.embed("Express shipping")
    second = embedder.embed("THE EXPRESS AND SHIPPING")

    assert first == second


def test_all_stopwords_return_zero_vector():
    embedder = HashingEmbedder()

    vector = embedder.embed("the and is for you")

    assert all(value == 0.0 for value in vector)