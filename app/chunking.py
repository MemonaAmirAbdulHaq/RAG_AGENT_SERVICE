def chunk_words(
    text: str,
    size: int = 60,
    overlap: int = 10
) -> list[str]:

    if size <= 0:
        raise ValueError("size must be greater than 0")

    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be non-negative and smaller than size")

    words = text.split()

    if not words:
        return []

    chunks = []
    step = size - overlap

    for start in range(0, len(words), step):
        chunk = words[start:start + size]
        chunks.append(" ".join(chunk))

        if start + size >= len(words):
            break

    return chunks