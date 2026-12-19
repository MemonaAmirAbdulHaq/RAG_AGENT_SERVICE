import pytest

from app.chunking import chunk_words


def test_chunks_have_correct_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(130))

    chunks = chunk_words(text, size=60, overlap=10)

    assert len(chunks) == 3
    assert len(chunks[0].split()) == 60
    assert len(chunks[1].split()) == 60
    assert len(chunks[2].split()) == 30

    assert chunks[0].split()[-10:] == chunks[1].split()[:10]
    assert chunks[1].split()[-10:] == chunks[2].split()[:10]


def test_short_text_returns_one_chunk():
    assert chunk_words("hello world", size=60) == ["hello world"]


def test_blank_text_returns_empty_list():
    assert chunk_words("   ") == []


@pytest.mark.parametrize(
    "size, overlap",
    [(60, 60), (60, 70), (0, 0), (10, -1)]
)
def test_invalid_parameters_raise_error(size, overlap):
    with pytest.raises(ValueError):
        chunk_words("hello world", size=size, overlap=overlap)