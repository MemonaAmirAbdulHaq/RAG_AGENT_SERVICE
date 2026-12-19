from app.llm import FakeLLM


def test_fake_llm_returns_first_context_sentence():
    llm = FakeLLM()

    prompt = """Answer using context.
Context:
[returns#1] Refunds take 5 days. Shipping costs are refunded only for damaged books.
Question: When do refunds arrive?
"""

    assert llm.complete(prompt) == "Refunds take 5 days. [returns#1]"


def test_fake_llm_returns_idk_without_context():
    llm = FakeLLM()

    prompt = """Answer using context.
Context:
Question: What is the student discount?
"""

    assert llm.complete(prompt) == "I don't know based on the documents."


def test_fake_llm_handles_text_without_sentence_punctuation():
    llm = FakeLLM()

    prompt = """Context:
[shipping#0] Express shipping takes two working days
Question: How long?
"""

    assert llm.complete(prompt) == (
        "Express shipping takes two working days [shipping#0]"
    )