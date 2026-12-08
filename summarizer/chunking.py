"""Splitting text so it fits a model's input limit.

The limit is in TOKENS, not words or characters, because the model sees subword
tokens ("unbelievable" may become un + believ + able). So the caller passes a
`count_tokens` function that uses the real tokenizer; tests pass a fake one.
"""

from summarizer.text_utils import split_sentences


def _split_long_sentence(sentence: str, count_tokens, limit: int) -> list[str]:
    """A single sentence bigger than the whole budget: cut it on word boundaries."""
    words = sentence.split()
    pieces, current = [], []
    for word in words:
        current.append(word)
        if count_tokens(" ".join(current)) > limit:
            current.pop()
            if current:
                pieces.append(" ".join(current))
            current = [word]
    if current:
        pieces.append(" ".join(current))
    return pieces


def chunk_by_tokens(text: str, count_tokens, limit: int) -> list[str]:
    """Group whole sentences into chunks of at most `limit` tokens.

    Sentences are never cut in the middle unless one sentence alone exceeds the
    limit, because a half sentence summarises badly.
    """
    if limit <= 0:
        raise ValueError("limit must be positive")

    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for sentence in split_sentences(text):
        size = count_tokens(sentence)
        if size > limit:
            if current:
                chunks.append(" ".join(current))
                current, current_tokens = [], 0
            chunks.extend(_split_long_sentence(sentence, count_tokens, limit))
            continue
        if current and current_tokens + size > limit:
            chunks.append(" ".join(current))
            current, current_tokens = [], 0
        current.append(sentence)
        current_tokens += size

    if current:
        chunks.append(" ".join(current))
    return chunks
