"""Step 1 of Stage 1: raw document text -> clean sentences.

Garbage in, garbage out: boilerplate ("Subscribe to our newsletter") is removed here,
before any embedding or ranking, because TextRank would otherwise love it
(it is similar to every other copy of itself across documents).
"""

import re
from dataclasses import dataclass

# Abbreviations whose trailing dot must not end a sentence.
_ABBREV = ("Mr", "Mrs", "Ms", "Dr", "Prof", "Sr", "Jr", "St", "vs", "etc", "No", "Inc", "Ltd", "Corp")
_DOT = "․"  # placeholder for a protected dot

BOILERPLATE = re.compile(
    r"subscribe|newsletter|click here|read more|sign up|follow us|all rights reserved|"
    r"cookie|advertisement|share this|privacy policy|terms of (use|service)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Sentence:
    text: str
    doc_id: int
    position: int  # index of the sentence inside its document


def clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)  # strip HTML tags
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n+", " ", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    """Rule-based splitter (no NLTK download needed)."""
    text = clean_text(text)
    for abbr in _ABBREV:
        text = text.replace(f"{abbr}.", f"{abbr}{_DOT}")
    text = re.sub(r"\b([A-Z])\.", rf"\1{_DOT}", text)  # initials such as "J. Smith"
    parts = re.split(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(])", text)
    return [p.replace(_DOT, ".").strip() for p in parts if p.strip()]


def _normalise(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def prepare_sentences(
    docs: list[str], min_words: int = 5, max_words: int = 80
) -> list[Sentence]:
    """Split every document, drop boilerplate/too short/too long sentences, and keep
    only the first copy of an exactly repeated sentence (wire copy is often duplicated)."""
    seen: set[str] = set()
    out: list[Sentence] = []
    for doc_id, doc in enumerate(docs):
        for position, sent in enumerate(split_sentences(doc)):
            n_words = len(sent.split())
            if n_words < min_words or n_words > max_words:
                continue
            if BOILERPLATE.search(sent):
                continue
            key = _normalise(sent)
            if key in seen:
                continue
            seen.add(key)
            out.append(Sentence(sent, doc_id, position))
    return out
