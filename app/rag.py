import re
from dataclasses import dataclass

from app.store import Chunk, InMemoryVectorStore
from app.llm import LLM


@dataclass
class Answer:
    text: str
    citations: list[str]


def build_prompt(question: str, chunks: list[Chunk]) -> str:

    lines = [
        "Answer the question using only the provided context. Cite chunk IDs in square brackets.",
        "Context:"
    ]

    for chunk in chunks:
        lines.append(f"[{chunk.id}] {chunk.text}")

    lines.append(f"Question: {question}")

    return "\n".join(lines)


def answer(
    question: str,
    store: InMemoryVectorStore,
    llm: LLM,
    k: int = 3,
    min_score: float = 0.1
) -> Answer:

    results = store.search(question, k=k)

    relevant = [
        chunk
        for chunk, score in results
        if score >= min_score
    ]

    if not relevant:
        return Answer(
            "I don't know based on the documents.",
            []
        )

    prompt = build_prompt(question, relevant)

    response = llm.complete(prompt)

    valid_ids = {chunk.id for chunk in relevant}

    citations = []
    for citation in re.findall(r"\[([^\]]+)\]", response):
        if citation in valid_ids and citation not in citations:
            citations.append(citation)

    return Answer(response, citations)