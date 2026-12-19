from app.embedding import HashingEmbedder
from app.llm import FakeLLM
from app.rag import answer, build_prompt
from app.store import Chunk, InMemoryVectorStore


def make_store():
    store = InMemoryVectorStore(HashingEmbedder())

    store.add([
        Chunk(
            "accounts#0",
            "accounts",
            "To reset your password, choose Forgot password on the sign-in page."
        ),
        Chunk(
            "returns#0",
            "returns",
            "You can return a printed book within 30 days of delivery."
        ),
        Chunk(
            "shipping#0",
            "shipping",
            "Express shipping takes 2 to 3 working days."
        ),
    ])

    return store


def test_build_prompt_contains_question_and_chunk():
    chunk = Chunk("returns#0", "returns", "Books can be returned.")

    prompt = build_prompt("How do returns work?", [chunk])

    assert "How do returns work?" in prompt
    assert "[returns#0] Books can be returned." in prompt


def test_answer_password_question():
    result = answer(
        "How do I reset my password?",
        make_store(),
        FakeLLM()
    )

    assert "Forgot password" in result.text
    assert result.citations == ["accounts#0"]


def test_answer_return_question():
    result = answer(
        "Can I return a printed book?",
        make_store(),
        FakeLLM()
    )

    assert "30 days" in result.text
    assert result.citations == ["returns#0"]


def test_no_good_chunk_means_no_model_call():

    class SpyLLM:

        def __init__(self):
            self.prompts = []

        def complete(self, prompt):
            self.prompts.append(prompt)
            return "Unexpected answer"

    llm = SpyLLM()

    result = answer(
        "Is there a student discount?",
        make_store(),
        llm,
        min_score=0.9
    )

    assert result.text == "I don't know based on the documents."
    assert result.citations == []
    assert llm.prompts == []


def test_citations_only_include_retrieved_chunks():

    class GhostLLM:

        def complete(self, prompt):
            return "Books can be returned. [returns#0] [fake#99] [returns#0]"

    result = answer(
        "Can I return a printed book?",
        make_store(),
        GhostLLM()
    )

    assert result.citations == ["returns#0"]


def test_prompt_contains_at_most_k_chunks():

    class PromptSpy:

        def __init__(self):
            self.prompt = ""

        def complete(self, prompt):
            self.prompt = prompt
            return "Answer [accounts#0]"

    llm = PromptSpy()

    answer(
        "How do I reset my password?",
        make_store(),
        llm,
        k=2
    )

    context_lines = [
        line for line in llm.prompt.splitlines()
        if line.startswith("[")
    ]

    assert len(context_lines) <= 2