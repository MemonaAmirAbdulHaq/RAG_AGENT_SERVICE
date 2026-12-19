import re
from typing import Protocol


class LLM(Protocol):

    def complete(self, prompt: str) -> str:
        ...


class FakeLLM:

    def complete(self, prompt: str) -> str:

        for line in prompt.splitlines():

            match = re.match(r"^\[([^\]]+)\] (.+)$", line)

            if match:
                chunk_id = match.group(1)
                text = match.group(2)

                sentence = re.split(
                    r"(?<=[.!?])\s",
                    text,
                    maxsplit=1
                )[0]

                return f"{sentence} [{chunk_id}]"

        return "I don't know based on the documents."