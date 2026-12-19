from pathlib import Path

from app.chunking import chunk_words
from app.store import Chunk


def load_chunks(
    folder: str,
    size: int = 60,
    overlap: int = 10
) -> list[Chunk]:

    chunks = []

    paths = sorted(Path(folder).glob("*.md"))

    for path in paths:

        text = path.read_text(encoding="utf-8")

        text_chunks = chunk_words(
            text,
            size=size,
            overlap=overlap
        )

        doc_id = path.stem

        for position, chunk_text in enumerate(text_chunks):

            chunk = Chunk(
                id=f"{doc_id}#{position}",
                doc_id=doc_id,
                text=chunk_text
            )

            chunks.append(chunk)

    return chunks