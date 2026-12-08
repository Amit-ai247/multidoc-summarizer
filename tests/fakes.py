"""Stand-ins for the real model, so the whole pipeline is testable offline.

Same idea as the fake embedder and fake LLM in the RAG project: the logic under
test is the chunking and the map-reduce loop, not Hugging Face.
"""


def word_tokens(text: str) -> int:
    """Pretend one word is one token. Enough to test budget arithmetic."""
    return len(text.split())


class FakeSummarizer:
    """Records what it was asked to summarise and returns a predictable shortening."""

    def __init__(self, max_input_tokens: int = 20, keep_words: int = 3):
        self.max_input_tokens = max_input_tokens
        self.keep_words = keep_words
        self.calls: list[str] = []

    def count_tokens(self, text: str) -> int:
        return word_tokens(text)

    def summarize(self, text: str, max_tokens: int = 160, min_tokens: int = 50) -> str:
        self.calls.append(text)
        return " ".join(text.split()[: self.keep_words])


class StubbornSummarizer(FakeSummarizer):
    """Never shortens anything: used to prove the loop still terminates."""

    def summarize(self, text: str, max_tokens: int = 160, min_tokens: int = 50) -> str:
        self.calls.append(text)
        return text
